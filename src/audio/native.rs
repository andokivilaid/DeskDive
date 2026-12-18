//! CoreAudio and WASAPI use the device's native format. Conversion keeps the
//! model interface mono, signed, and independent of the hardware clock.

use std::{
    collections::VecDeque,
    sync::{
        Mutex,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    time::Duration,
};

use cpal::{
    Device, FromSample, Sample, SampleFormat, SizedSample, Stream, StreamConfig,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use tokio::sync::{Notify, watch};

use super::{rate::Converter, *};

#[derive(Default)]
pub(super) struct CpalAudio {
    output: Mutex<Output>,
}

#[derive(Default)]
struct Output {
    generation: u64,
    player: Option<Player>,
}

struct Player {
    stream: Stream,
    tx: mpsc::Sender<Pcm>,
    error: watch::Receiver<Option<String>>,
    progress: Arc<Progress>,
}

#[derive(Default)]
struct Progress {
    packets: AtomicUsize,
    drain_ns: AtomicU64,
    drained: Notify,
}

fn unavailable(error: impl ToString) -> AudioError {
    AudioError::Unavailable(error.to_string())
}

// Both directions use the device's advertised sample format and layout.
macro_rules! build_stream {
    ($build:ident, $device:expr, $supported:expr, $($arg:expr),+) => {{
        let supported = $supported.map_err(unavailable)?;
        let config = supported.config();
        match supported.sample_format() {
            SampleFormat::F32 => $build::<f32>($device, config, $($arg),+),
            SampleFormat::F64 => $build::<f64>($device, config, $($arg),+),
            SampleFormat::I16 => $build::<i16>($device, config, $($arg),+),
            SampleFormat::I24 => $build::<cpal::I24>($device, config, $($arg),+),
            SampleFormat::I32 => $build::<i32>($device, config, $($arg),+),
            SampleFormat::U16 => $build::<u16>($device, config, $($arg),+),
            other => return Err(unavailable(other)),
        }.map_err(unavailable)?
    }};
}

impl AudioBackend for CpalAudio {
    fn capture_16k(&self) -> BoxStream<'static, Result<Pcm, AudioError>> {
        let (tx, rx) = mpsc::channel(CAPTURE_QUEUE_DEPTH);
        tokio::spawn(async move {
            let (failed, mut errors) = mpsc::channel(1);
            let error = match microphone(tx.clone(), failed) {
                Err(error) => error,
                Ok(_stream) => tokio::select! {
                    _ = tx.closed() => return,
                    Some(error) = errors.recv() => error,
                },
            };
            let _ = tx.send(Err(error)).await;
        });
        capture_stream(rx)
    }

    fn play_24k(&self, pcm: Pcm) -> BoxFuture<'_, Result<(), AudioError>> {
        let generation = self.output.lock().unwrap().generation;
        Box::pin(async move {
            let (tx, progress, mut error) = {
                let mut output = self.output.lock().unwrap();
                if pcm.is_empty() || generation != output.generation {
                    return Ok(());
                }
                if output.player.is_none() {
                    output.player = Some(Player::open()?);
                }
                let player = output.player.as_ref().unwrap();
                (
                    player.tx.clone(),
                    player.progress.clone(),
                    player.error.clone(),
                )
            };
            for packet in pcm.chunks(480) {
                tokio::select! {
                    biased;
                    failure = error.wait_for(Option::is_some) => {
                        // The error sender and data receiver close together on flush.
                        return match failure {
                            Ok(message) => Err(AudioError::Playback(message.clone().unwrap())),
                            Err(_) => Ok(()),
                        };
                    }
                    slot = tx.reserve() => {
                        let Ok(slot) = slot else { return Ok(()) };
                        progress.packets.fetch_add(1, Ordering::Release);
                        slot.send(packet.to_vec());
                    }
                }
            }
            Ok(())
        })
    }

    fn flush_playback(&self) -> BoxFuture<'_, Result<(), AudioError>> {
        Box::pin(async {
            let mut output = self.output.lock().unwrap();
            output.generation += 1;
            // Destroy the stream, including callback-local samples, device
            // buffers and the receiver awaited by any blocked producers.
            if let Some(player) = output.player.take() {
                player.progress.drained.notify_waiters();
            }
            Ok(())
        })
    }

    fn is_playing(&self) -> bool {
        self.output
            .lock()
            .unwrap()
            .player
            .as_ref()
            .is_some_and(|player| {
                player.error.borrow().is_none()
                    && (player.progress.packets.load(Ordering::Acquire) != 0
                        || player.stream.now().as_nanos()
                            < u128::from(player.progress.drain_ns.load(Ordering::Acquire)))
            })
    }

    fn wait_playback_drained(&self) -> BoxFuture<'static, ()> {
        let state = {
            let output = self.output.lock().unwrap();
            output.player.as_ref().and_then(|player| {
                if player.error.borrow().is_some() {
                    return None;
                }
                let packets = player.progress.packets.load(Ordering::Acquire);
                let now_ns = player.stream.now().as_nanos();
                let drain_ns = u128::from(player.progress.drain_ns.load(Ordering::Acquire));
                let tail = drain_ns
                    .checked_sub(now_ns)
                    .map(|ns| Duration::from_nanos(ns.min(u128::from(u64::MAX)) as u64));
                Some((player.progress.clone(), packets, tail))
            })
        };
        Box::pin(async move {
            let Some((progress, packets, tail)) = state else {
                return;
            };
            if packets > 0 {
                let notified = progress.drained.notified();
                if progress.packets.load(Ordering::Acquire) > 0 {
                    notified.await;
                }
            } else if let Some(delay) = tail {
                tokio::time::sleep(delay).await;
            }
        })
    }
}

fn microphone(
    tx: mpsc::Sender<Result<Pcm, AudioError>>,
    failed: mpsc::Sender<AudioError>,
) -> Result<Stream, AudioError> {
    let device = cpal::default_host()
        .default_input_device()
        .ok_or_else(|| unavailable(std::io::ErrorKind::NotFound))?;
    let stream = build_stream!(input, &device, device.default_input_config(), tx, failed);
    stream.play().map_err(unavailable)?;
    Ok(stream)
}

fn input<T: SizedSample>(
    device: &Device,
    config: StreamConfig,
    tx: mpsc::Sender<Result<Pcm, AudioError>>,
    failed: mpsc::Sender<AudioError>,
) -> Result<Stream, cpal::Error>
where
    f32: FromSample<T>,
{
    let mut resample = Converter::new(config.sample_rate, 16_000);
    let mut packet = Vec::with_capacity(CAPTURE_SAMPLES);
    let channels = usize::from(config.channels);
    device.build_input_stream(
        config,
        move |data: &[T], _| {
            for frame in data.chunks_exact(channels) {
                let mono =
                    frame.iter().map(|&s| f32::from_sample(s)).sum::<f32>() / channels as f32;
                resample.push(mono, |sample| {
                    packet.push(i16::from_sample(sample));
                    if packet.len() == CAPTURE_SAMPLES {
                        // Never block the hardware callback on a slow consumer.
                        let complete =
                            std::mem::replace(&mut packet, Vec::with_capacity(CAPTURE_SAMPLES));
                        let _ = tx.try_send(Ok(complete));
                    }
                });
            }
        },
        move |error| report_capture_error(error, &failed),
        None,
    )
}

fn report_capture_error(error: cpal::Error, failed: &mpsc::Sender<AudioError>) {
    if error.kind() == cpal::ErrorKind::Xrun {
        tracing::debug!("Ignoring transient audio capture xrun: {error}");
        return;
    }
    let _ = failed.try_send(AudioError::Capture(error.to_string()));
}

impl Player {
    fn open() -> Result<Self, AudioError> {
        let device = cpal::default_host()
            .default_output_device()
            .ok_or_else(|| unavailable(std::io::ErrorKind::NotFound))?;
        let (tx, rx) = mpsc::channel(QUEUE_DEPTH);
        let (failed, error) = watch::channel(None);
        let progress = Arc::new(Progress::default());
        let stream = build_stream!(
            output,
            &device,
            device.default_output_config(),
            rx,
            failed,
            progress.clone()
        );
        stream.play().map_err(unavailable)?;
        Ok(Self {
            stream,
            tx,
            error,
            progress,
        })
    }
}

fn output<T: SizedSample + FromSample<f32>>(
    device: &Device,
    config: StreamConfig,
    mut rx: mpsc::Receiver<Pcm>,
    failed: watch::Sender<Option<String>>,
    progress: Arc<Progress>,
) -> Result<Stream, cpal::Error> {
    let mut resample = Converter::new(24_000, config.sample_rate);
    let mut samples = VecDeque::with_capacity(config.sample_rate.div_ceil(50) as usize);
    device.build_output_stream(
        config,
        move |data: &mut [T], info| {
            let mut played = 0;
            let mut completed = 0;
            // CPAL pre-fills the remainder with silence on underrun.
            'frames: for frame in data.chunks_exact_mut(usize::from(config.channels)) {
                while samples.is_empty() {
                    let Ok(packet) = rx.try_recv() else {
                        break 'frames;
                    };
                    for sample in packet {
                        resample.push(f32::from_sample(sample), |s| samples.push_back(s));
                    }
                    if samples.is_empty() {
                        completed += 1;
                    }
                }
                frame.fill(T::from_sample(samples.pop_front().unwrap()));
                played += 1;
                if samples.is_empty() {
                    completed += 1;
                }
            }
            if played > 0 {
                let duration =
                    Duration::from_secs_f64(f64::from(played) / f64::from(config.sample_rate));
                let end = info.timestamp().playback + duration;
                progress
                    .drain_ns
                    .store(end.as_nanos() as u64, Ordering::Release);
            }
            if completed > 0 && progress.packets.fetch_sub(completed, Ordering::AcqRel) == completed
            {
                progress.drained.notify_waiters();
            }
        },
        move |error| {
            if error.kind() == cpal::ErrorKind::Xrun {
                tracing::debug!("Ignoring transient audio playback xrun: {error}");
                return;
            }
            let _ = failed.send(Some(error.to_string()));
        },
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_ignores_xruns_and_reports_device_loss() {
        let (failed, mut errors) = mpsc::channel(1);

        report_capture_error(cpal::ErrorKind::Xrun.into(), &failed);
        assert_eq!(
            errors.try_recv().unwrap_err(),
            mpsc::error::TryRecvError::Empty
        );

        let error = cpal::Error::new(cpal::ErrorKind::DeviceNotAvailable);
        let message = error.to_string();
        report_capture_error(error, &failed);
        assert!(matches!(errors.try_recv(), Ok(AudioError::Capture(error)) if error == message));
    }
}
