use std::{sync::Arc, time::Duration};

use futures::{future::BoxFuture, stream::BoxStream};
use thiserror::Error;
use tokio::sync::mpsc;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
pub use linux::LinuxAudio;

#[cfg(target_os = "macos")]
mod macos_vpio;
#[cfg(any(target_os = "macos", target_os = "windows"))]
mod native;
#[cfg(any(test, target_os = "macos", target_os = "windows"))]
mod rate;

mod mock;
pub use mock::MockAudio;

const QUEUE_DEPTH: usize = 8;
const CAPTURE_QUEUE_DEPTH: usize = 64;
const CAPTURE_SAMPLES: usize = 320;

fn capture_stream(
    mut receiver: mpsc::Receiver<Result<Pcm, AudioError>>,
) -> BoxStream<'static, Result<Pcm, AudioError>> {
    Box::pin(futures::stream::poll_fn(move |cx| receiver.poll_recv(cx)))
}

pub use crate::models::Pcm;

/// Open devices lazily, when a capture stream or playback is requested.
pub fn platform_audio() -> Result<Arc<dyn AudioBackend>, AudioError> {
    #[cfg(target_os = "linux")]
    {
        Ok(Arc::new(LinuxAudio::new()))
    }
    #[cfg(target_os = "macos")]
    {
        Ok(Arc::new(macos_vpio::VpioAudio::default()))
    }
    #[cfg(target_os = "windows")]
    {
        Ok(Arc::new(native::CpalAudio::default()))
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        Err(AudioError::Unavailable(std::env::consts::OS.into()))
    }
}

pub trait AudioBackend: Send + Sync {
    fn capture_16k(&self) -> BoxStream<'static, Result<Pcm, AudioError>>;
    fn play_24k(&self, pcm: Pcm) -> BoxFuture<'_, Result<(), AudioError>>;
    /// Discard both queued and currently playing samples on interruption.
    fn flush_playback(&self) -> BoxFuture<'_, Result<(), AudioError>>;
    fn is_playing(&self) -> bool;
    /// Resolves when queued or hardware-buffered playback finishes draining.
    fn wait_playback_drained(&self) -> BoxFuture<'static, ()> {
        Box::pin(tokio::time::sleep(Duration::from_millis(10)))
    }
    /// True when capture already applies OS/hardware acoustic echo cancellation.
    fn has_hardware_aec(&self) -> bool {
        false
    }
}

#[derive(Debug, Error)]
pub enum AudioError {
    #[error("Audio unavailable: {0}")]
    Unavailable(String),
    #[error("Audio capture failed: {0}")]
    Capture(String),
    #[error("Audio playback failed: {0}")]
    Playback(String),
}

#[cfg(test)]
mod tests;
