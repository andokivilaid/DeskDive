//! Transcriptions take a file, not an unbounded microphone stream. End a WAV
//! on trailing silence or at the segment limit, and flush the final partial WAV.
use std::{
    collections::VecDeque,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use futures::StreamExt;
use uuid::Uuid;

use super::{Ctx, Input, ModelError, Output, Pcm, ProfileConfig, Speech, SpeechEvent};
use crate::models::brain::transport::{Events, Records, Transport, invalid_response, output};

const RATE: usize = 16_000;
const BLOCK: usize = RATE / 50;
const PRE_ROLL: usize = 4 * BLOCK; // 80 ms, including the first loud block
const MIN_FLOOR: f32 = 160.0;
const MAX_FLOOR: f32 = 512.0;
const MAX_SAMPLES: usize = RATE * 30;
const SILENCE: usize = RATE * 2 / 5;

fn stream_rejected(message: &str) -> bool {
    let status = message
        .split_once(" (")
        .map_or(message, |(status, _)| status);
    matches!(status, "HTTP 400" | "HTTP 422" | "HTTP 501")
}

#[derive(Clone)]
pub(super) struct Transcriber {
    transport: Transport,
    model: String,
    streaming: Arc<AtomicBool>,
}

impl Transcriber {
    pub fn new(profile: &ProfileConfig, key: Option<&str>) -> Result<Self, ModelError> {
        let endpoint = profile.endpoint_url()?;
        let transport = Transport::new(endpoint, key, "authorization")?;
        if transport.websocket() {
            return Err(ModelError::Config(
                "Transcription requires an HTTP endpoint".into(),
            ));
        }
        let model = profile
            .model
            .clone()
            .unwrap_or_else(|| "gpt-4o-mini-transcribe".into());
        Ok(Self {
            transport,
            streaming: Arc::new(AtomicBool::new(model != "whisper-1")),
            model,
        })
    }

    async fn transcribe(
        &self,
        pcm: &[i16],
        events: &Events<SpeechEvent>,
    ) -> Result<(), ModelError> {
        let try_stream = self.streaming.load(Ordering::Relaxed);
        let send = |stream| {
            let boundary = Uuid::new_v4().simple().to_string();
            let request = self
                .transport
                .post("/audio/transcriptions")
                .header(
                    "content-type",
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(multipart(&boundary, &self.model, pcm, stream));
            Records::send(request)
        };
        let (mut records, retried_without_streaming) = match send(try_stream).await {
            Ok(records) => (records, false),
            Err(ModelError::Transport(ref msg)) if try_stream && stream_rejected(msg) => {
                (send(false).await?, true)
            }
            Err(error) => return Err(error),
        };
        let mut text = String::new();
        while let Some(record) = records.next().await? {
            match record["type"].as_str() {
                Some("transcript.text.delta") => {
                    text.push_str(record["delta"].as_str().ok_or_else(invalid_response)?);
                    events.emit(SpeechEvent::Partial(text.clone())).await?;
                }
                Some("transcript.text.done") | None => {
                    let final_text = record["text"].as_str().ok_or_else(invalid_response)?;
                    if retried_without_streaming {
                        self.streaming.store(false, Ordering::Relaxed);
                    }
                    events.emit(SpeechEvent::Final(final_text.into())).await?;
                    return events.emit(SpeechEvent::SpeechEnded).await;
                }
                _ => {}
            }
        }
        Err(ModelError::Protocol(
            "Transcription ended without final text".into(),
        ))
    }
}

// Zero padding can share a block with a short clip. Keep it in the WAV
// and count the trailing samples toward the pause without diluting the RMS.
fn block_level(block: &[i16]) -> (f32, usize) {
    let Some(last) = block.iter().rposition(|&s| s != 0) else {
        return (0.0, block.len());
    };
    let first = block.iter().take_while(|&&s| s == 0).count();
    let signal = &block[first..=last];
    let energy: u64 = signal
        .iter()
        .map(|&s| {
            let x = i64::from(s);
            (x * x) as u64
        })
        .sum();
    let rms = (energy as f32 / signal.len() as f32).sqrt();
    (rms, block.len() - last - 1)
}

struct VoiceGate {
    floor: f32,
    pre_roll: VecDeque<i16>,
    pending_samples: usize,
    in_speech: bool,
    quiet: usize,
    samples: Vec<i16>,
}

impl VoiceGate {
    fn new() -> Self {
        Self {
            floor: MIN_FLOOR,
            pre_roll: VecDeque::with_capacity(PRE_ROLL),
            pending_samples: 0,
            in_speech: false,
            quiet: 0,
            samples: Vec::new(),
        }
    }

    // A clip consisting of just one loud block can also be confirmed by
    // digital silence or EOF. A lone spike amid mic noise doesn't qualify.
    fn isolated_burst(&self) -> bool {
        self.pending_samples != 0 && self.pending_samples == self.pre_roll.len()
    }

    fn starts(&mut self, block: &[i16], level: f32) -> bool {
        let loud = level >= 3.0 * self.floor;
        if (loud && self.pending_samples != 0) || (level == 0.0 && self.isolated_burst()) {
            self.pending_samples = 0;
            return true;
        }

        self.pending_samples = if loud { block.len() } else { 0 };
        // At startup the onset threshold can be below MAX_FLOOR. Let even
        // an unconfirmed peak in the ambient range inform the next block.
        if !loud || level <= MAX_FLOOR {
            // Adapt upward quickly within the ambient cap so a short warm-up noise
            // raises the noise floor before speech starts, while decaying slowly.
            let alpha = if level > self.floor { 0.40 } else { 0.05 };
            self.floor = (self.floor + alpha * (level - self.floor)).clamp(MIN_FLOOR, MAX_FLOOR);
        }
        if level == 0.0 {
            self.pre_roll.clear();
        } else {
            let excess = (self.pre_roll.len() + block.len()).saturating_sub(PRE_ROLL);
            self.pre_roll.drain(..excess);
            self.pre_roll.extend(block);
        }
        false
    }

    // Digital silence can complete a pause partway through a block. Finish
    // at that exact sample even if the microphone sends nothing more.
    fn completes_pause(&self, block: &[i16]) -> bool {
        self.in_speech && self.quiet + block.len() == SILENCE && block.iter().all(|&s| s == 0)
    }
}

impl Transcriber {
    async fn process_block(
        &self,
        gate: &mut VoiceGate,
        block: &[i16],
        events: &Events<SpeechEvent>,
    ) -> Result<(), ModelError> {
        let (level, padding) = block_level(block);
        if !gate.in_speech {
            if !gate.starts(block, level) {
                gate.quiet = padding;
                return Ok(());
            }
            gate.samples.extend(gate.pre_roll.drain(..));
            events.emit(SpeechEvent::SpeechStarted).await?;
        }
        gate.samples.extend_from_slice(block);
        // Lower release threshold keeps quieter syllables in the same turn.
        gate.quiet = if level < 2.0 * gate.floor {
            gate.quiet + block.len()
        } else {
            padding
        };
        // A full WAV leaves the gate and any partial pause intact.
        gate.in_speech = gate.quiet < SILENCE;
        if !gate.in_speech || gate.samples.len() == MAX_SAMPLES {
            self.flush(gate, events).await?;
        }
        Ok(())
    }

    async fn flush(
        &self,
        gate: &mut VoiceGate,
        events: &Events<SpeechEvent>,
    ) -> Result<(), ModelError> {
        // A pause can straddle the WAV limit. Its remainder alone isn't speech.
        if gate.samples.len() > gate.quiet {
            self.transcribe(&gate.samples, events).await?;
        }
        gate.samples.clear();
        Ok(())
    }
}

impl Speech for Transcriber {
    fn open(&self, ctx: Ctx, mut pcm: Input<Pcm>) -> Output<SpeechEvent> {
        let client = self.clone();
        output(ctx, move |events| async move {
            let mut gate = VoiceGate::new();
            let mut block = Vec::with_capacity(BLOCK);
            while let Some(frame) = pcm.next().await {
                tokio::task::consume_budget().await;
                for sample in frame {
                    block.push(sample);
                    if block.len() == BLOCK || gate.completes_pause(&block) {
                        client.process_block(&mut gate, &block, &events).await?;
                        block.clear();
                    }
                }
            }
            if !block.is_empty() {
                client.process_block(&mut gate, &block, &events).await?;
            }
            if gate.isolated_burst() {
                gate.samples.extend(gate.pre_roll.drain(..));
                events.emit(SpeechEvent::SpeechStarted).await?;
            }
            client.flush(&mut gate, &events).await
        })
    }
}

// The frozen reqwest feature set omits multipart. Each upload has a fresh
// boundary, a model field, an optional stream field, and a little-endian PCM WAV.
fn multipart(boundary: &str, model: &str, pcm: &[i16], stream: bool) -> Vec<u8> {
    let size = (pcm.len() * 2) as u32;
    let mut bytes = Vec::with_capacity(pcm.len() * 2 + 256 + boundary.len() * 4 + model.len());
    let push_field = |buf: &mut Vec<u8>, name: &str| {
        buf.extend_from_slice(b"--");
        buf.extend_from_slice(boundary.as_bytes());
        buf.extend_from_slice(b"\r\nContent-Disposition: form-data; name=\"");
        buf.extend_from_slice(name.as_bytes());
        buf.push(b'"');
    };
    push_field(&mut bytes, "model");
    bytes.extend_from_slice(b"\r\n\r\n");
    bytes.extend_from_slice(model.as_bytes());
    bytes.extend_from_slice(b"\r\n");
    if stream {
        push_field(&mut bytes, "stream");
        bytes.extend_from_slice(b"\r\n\r\ntrue\r\n");
    }
    push_field(&mut bytes, "file");
    bytes.extend_from_slice(b"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n");

    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + size).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    bytes.extend_from_slice(&1_u16.to_le_bytes()); // mono
    bytes.extend_from_slice(&(RATE as u32).to_le_bytes());
    bytes.extend_from_slice(&(RATE as u32 * 2).to_le_bytes());
    bytes.extend_from_slice(&2_u16.to_le_bytes());
    bytes.extend_from_slice(&16_u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&size.to_le_bytes());
    for &sample in pcm {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    bytes.extend_from_slice(b"\r\n--");
    bytes.extend_from_slice(boundary.as_bytes());
    bytes.extend_from_slice(b"--\r\n");
    bytes
}

#[cfg(test)]
mod tests {
    use super::stream_rejected;

    #[test]
    fn retry_only_recognized_http_statuses_with_or_without_details() {
        for status in ["HTTP 400", "HTTP 422", "HTTP 501"] {
            assert!(stream_rejected(status));
            assert!(stream_rejected(&format!("{status} (unsupported stream)")));
        }
        for other in [
            "HTTP 4000",
            "HTTP 401",
            "HTTP 503 (HTTP 422)",
            "HTTP request failed",
        ] {
            assert!(!stream_rejected(other));
        }
    }
}
