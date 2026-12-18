//! Playback is queued faster than real time. Keep only a time range and
//! mean-square level per chunk, never a recording of the output.
use std::{collections::VecDeque, time::Duration};
use tokio::time::Instant;

const ECHO_TAIL: Duration = Duration::from_millis(150);
const VOICE_HOLD: Duration = Duration::from_millis(400);
const SILENCE_POWER: f64 = 64.0 * 64.0;
const MIN_VOICE_POWER: f64 = 256.0 * 256.0;
const INITIAL_THRESHOLD: f64 = 0.5625;
const MIN_COUPLING: f64 = 0.015;
const MAX_COUPLING: f64 = 0.50;
const BARGE_IN_MARGIN: f64 = 3.0;
const CALIBRATION_CHUNKS: u32 = 4;
const MAX_CHUNKS: usize = 1024;

#[derive(Default)]
pub(super) struct EchoGate {
    playback: VecDeque<Chunk>,
    tail_end: Option<Instant>,
    voice_until: Option<Instant>,
    coupling: Option<f64>,
    calibration_chunks: u32,
}

struct Chunk {
    start: Instant,
    end: Instant,
    power: f64,
}

fn power(pcm: &[i16]) -> f64 {
    let sum: u64 = pcm
        .iter()
        .map(|&s| {
            let x = i64::from(s);
            (x * x) as u64
        })
        .sum();
    sum as f64 / pcm.len().max(1) as f64
}

impl EchoGate {
    pub fn speaker(&mut self, pcm: &[i16]) {
        let now = Instant::now();
        self.expire(now);
        let duration = Duration::from_secs_f64(pcm.len() as f64 / 24_000.0);
        let start = self.tail_end.map_or(now, |end| end.max(now));
        let end = start + duration;
        self.tail_end = Some(end);
        let chunk_power = power(pcm);
        if chunk_power < SILENCE_POWER {
            return;
        }
        if self.playback.len() >= MAX_CHUNKS
            && let Some(last) = self.playback.back_mut()
        {
            last.end = end;
            last.power = last.power.max(chunk_power);
            return;
        }
        self.playback.push_back(Chunk {
            start,
            end,
            power: chunk_power,
        });
    }

    fn expire(&mut self, now: Instant) {
        while self
            .playback
            .front()
            .is_some_and(|c| now >= c.end + ECHO_TAIL)
        {
            self.playback.pop_front();
        }
    }

    fn speaker_power(&mut self, now: Instant) -> f64 {
        self.expire(now);
        self.playback
            .iter()
            .take_while(|chunk| chunk.start <= now)
            .map(|c| c.power)
            .fold(0.0, f64::max)
    }

    fn threshold(&self, speaker: f64) -> f64 {
        let ratio = if self.calibration_chunks >= CALIBRATION_CHUNKS {
            (self.coupling.unwrap_or(INITIAL_THRESHOLD) * BARGE_IN_MARGIN).min(INITIAL_THRESHOLD)
        } else {
            INITIAL_THRESHOLD
        };
        (speaker * ratio).max(MIN_VOICE_POWER)
    }

    pub fn microphone(&mut self, pcm: &[i16]) -> bool {
        let now = Instant::now();
        let speaker = self.speaker_power(now);
        if speaker < SILENCE_POWER {
            return true;
        }
        let mic = power(pcm);
        let threshold = self.threshold(speaker);
        // Require a distinct near-end signal above the measured acoustic echo
        // floor during playback. The server still decides when to interrupt.
        if mic > threshold {
            self.voice_until = Some(now + VOICE_HOLD);
            return true;
        }
        if self.voice_until.is_some_and(|end| now < end) {
            // Keep passing mid-word syllables during an active barge-in phrase.
            return mic >= MIN_VOICE_POWER;
        }
        let sample = (mic / speaker).clamp(MIN_COUPLING, MAX_COUPLING);
        self.coupling = Some(match self.coupling {
            Some(prev) => prev * 0.75 + sample * 0.25,
            None => sample,
        });
        self.calibration_chunks = self.calibration_chunks.saturating_add(1);
        false
    }

    pub fn allows_activity(&mut self) -> bool {
        let now = Instant::now();
        self.speaker_power(now) < SILENCE_POWER || self.voice_until.is_some_and(|end| now < end)
    }

    pub fn interrupted(&mut self) {
        self.playback.clear();
        self.tail_end = None;
        self.voice_until = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn queued_playback_and_tail_expire_independently_of_input_rate() {
        let mut gate = EchoGate::default();
        gate.speaker(&[0; 2400]);
        gate.speaker(&[1024; 4800]);
        assert!(gate.microphone(&[512; 320]));
        tokio::time::advance(Duration::from_millis(110)).await;
        assert!(!gate.microphone(&[512; 320]));
        tokio::time::advance(Duration::from_millis(330)).await;
        assert!(!gate.allows_activity());
        tokio::time::advance(Duration::from_millis(11)).await;
        assert!(gate.microphone(&[512; 320]));
        assert!(gate.allows_activity());
    }

    #[tokio::test(start_paused = true)]
    async fn speaker_playback_queue_stays_bounded() {
        let mut gate = EchoGate::default();
        for _ in 0..(MAX_CHUNKS + 40) {
            gate.speaker(&[1024; 480]);
        }
        assert!(gate.playback.len() <= MAX_CHUNKS);
        assert!(!gate.allows_activity());
        assert!(!gate.microphone(&[512; 320]));
    }

    #[tokio::test(start_paused = true)]
    async fn silent_tail_after_many_audible_chunks_does_not_extend_echo_suppression() {
        let mut gate = EchoGate::default();
        for _ in 0..128 {
            gate.speaker(&[1024; 480]);
        }
        for _ in 0..256 {
            gate.speaker(&[0; 480]);
        }
        assert_eq!(gate.playback.len(), 128);
        tokio::time::advance(Duration::from_millis(2_700)).await;
        assert!(!gate.allows_activity());
        tokio::time::advance(Duration::from_millis(20)).await;
        assert!(gate.allows_activity());
        assert!(gate.microphone(&[512; 320]));
    }

    #[tokio::test(start_paused = true)]
    async fn audible_chunks_after_long_silent_prefix_keep_exact_timing() {
        let mut gate = EchoGate::default();
        for _ in 0..128 {
            gate.speaker(&[0; 480]);
        }
        for _ in 0..40 {
            gate.speaker(&[1024; 480]);
        }
        tokio::time::advance(Duration::from_millis(20)).await;
        assert!(gate.allows_activity());
        tokio::time::advance(Duration::from_millis(2_550)).await;
        assert!(!gate.allows_activity());
        assert!(!gate.microphone(&[512; 320]));
    }

    #[tokio::test(start_paused = true)]
    async fn adapts_to_low_echo_coupling_for_normal_volume_barge_in() {
        let mut gate = EchoGate::default();
        gate.speaker(&[4000; 24_000]);
        // Simulate 4 chunks of quiet headphone/low-volume playback leakage.
        for _ in 0..4 {
            assert!(!gate.microphone(&[80; 320]));
        }
        // Normal speaking voice (1200 RMS vs 4000 digital speaker) now passes.
        assert!(gate.microphone(&[1200; 320]));
        assert!(gate.allows_activity());
        // Softer mid-word syllable continues during the barge-in hold window.
        assert!(gate.microphone(&[350; 320]));
    }
}
