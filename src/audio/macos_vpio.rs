//! macOS `VoiceProcessingIO` full-duplex audio with hardware Acoustic Echo
//! Cancellation (AEC), Noise Suppression, Automatic Gain Control (AGC), smooth
//! linear-interpolated 24 kHz -> 48 kHz playback, and instant zero-pop flush.
//! Falls back transparently to `CpalAudio` if VPIO cannot initialize.

use std::{
    ffi::c_void,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use tokio::sync::Notify;

use super::{native::CpalAudio, *};

#[repr(C)]
struct DeskDiveVpio {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn deskdive_vpio_start(
        ctx: *mut c_void,
        on_capture: extern "C" fn(*mut c_void, *const f32, u32),
        on_drained: extern "C" fn(*mut c_void),
    ) -> *mut DeskDiveVpio;
    fn deskdive_vpio_write_48k(v: *mut DeskDiveVpio, samples: *const f32, count: u32) -> u32;
    fn deskdive_vpio_flush(v: *mut DeskDiveVpio);
    fn deskdive_vpio_is_playing(v: *const DeskDiveVpio) -> bool;
    fn deskdive_vpio_stop(v: *mut DeskDiveVpio);
}

struct CaptureState {
    tx: Option<mpsc::Sender<Result<Pcm, AudioError>>>,
    /// Exact 3:1 (48 kHz -> 16 kHz) boxcar accumulator across callbacks.
    acc: f32,
    acc_count: u8,
    packet: Vec<i16>,
}

impl Default for CaptureState {
    fn default() -> Self {
        Self {
            tx: None,
            acc: 0.0,
            acc_count: 0,
            packet: Vec::with_capacity(CAPTURE_SAMPLES),
        }
    }
}

struct Shared {
    capture: Mutex<CaptureState>,
    playing: AtomicBool,
    drained: Notify,
}

struct Engine {
    raw: *mut DeskDiveVpio,
    /// Kept alive for the exact lifetime of `raw`; freed after `deskdive_vpio_stop`.
    shared: *const Shared,
    /// Previous 24 kHz sample for linear-interpolated 2:1 upsampling.
    prev_out: f32,
}

unsafe impl Send for Engine {}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe {
            deskdive_vpio_stop(self.raw);
            drop(Arc::from_raw(self.shared));
        }
    }
}

extern "C" fn on_capture(ctx: *mut c_void, samples: *const f32, count: u32) {
    if ctx.is_null() || samples.is_null() || count == 0 {
        return;
    }
    let shared = unsafe { &*(ctx as *const Shared) };
    let Ok(mut state) = shared.capture.try_lock() else {
        return;
    };
    if state.tx.is_none() {
        return;
    }
    let slice = unsafe { std::slice::from_raw_parts(samples, count as usize) };
    for &s in slice {
        state.acc += s;
        state.acc_count += 1;
        if state.acc_count == 3 {
            let avg = (state.acc / 3.0).clamp(-1.0, 1.0);
            let sample = (avg * f32::from(i16::MAX)).round() as i16;
            state.acc = 0.0;
            state.acc_count = 0;
            state.packet.push(sample);
            if state.packet.len() == CAPTURE_SAMPLES {
                let complete =
                    std::mem::replace(&mut state.packet, Vec::with_capacity(CAPTURE_SAMPLES));
                if let Some(tx) = &state.tx
                    && tx.try_send(Ok(complete)).is_err()
                    && tx.is_closed()
                {
                    state.tx = None;
                    return;
                }
            }
        }
    }
}

extern "C" fn on_drained(ctx: *mut c_void) {
    if ctx.is_null() {
        return;
    }
    let shared = unsafe { &*(ctx as *const Shared) };
    shared.playing.store(false, Ordering::Release);
    shared.drained.notify_waiters();
}

pub(super) struct VpioAudio {
    shared: Arc<Shared>,
    engine: Mutex<Option<Engine>>,
    fallback: CpalAudio,
    using_fallback: AtomicBool,
    generation: AtomicU64,
}

impl Default for VpioAudio {
    fn default() -> Self {
        Self {
            shared: Arc::new(Shared {
                capture: Mutex::new(CaptureState::default()),
                playing: AtomicBool::new(false),
                drained: Notify::new(),
            }),
            engine: Mutex::new(None),
            fallback: CpalAudio::default(),
            using_fallback: AtomicBool::new(false),
            generation: AtomicU64::new(0),
        }
    }
}

impl VpioAudio {
    fn ensure_started(&self) -> bool {
        if self.using_fallback.load(Ordering::Acquire) {
            return false;
        }
        let mut guard = self.engine.lock().unwrap();
        if guard.is_some() {
            return true;
        }
        let ctx_ptr = Arc::into_raw(self.shared.clone());
        let raw = unsafe { deskdive_vpio_start(ctx_ptr as *mut c_void, on_capture, on_drained) };
        if raw.is_null() {
            unsafe {
                drop(Arc::from_raw(ctx_ptr));
            }
            tracing::warn!("macOS VoiceProcessingIO unavailable; falling back to raw cpal audio");
            self.using_fallback.store(true, Ordering::Release);
            return false;
        }
        *guard = Some(Engine {
            raw,
            shared: ctx_ptr,
            prev_out: 0.0,
        });
        true
    }
}

impl AudioBackend for VpioAudio {
    fn capture_16k(&self) -> BoxStream<'static, Result<Pcm, AudioError>> {
        if !self.ensure_started() {
            return self.fallback.capture_16k();
        }
        let (tx, rx) = mpsc::channel(CAPTURE_QUEUE_DEPTH);
        let mut state = self.shared.capture.lock().unwrap();
        state.tx = Some(tx);
        state.acc = 0.0;
        state.acc_count = 0;
        state.packet.clear();
        capture_stream(rx)
    }

    fn play_24k(&self, pcm: Pcm) -> BoxFuture<'_, Result<(), AudioError>> {
        let generation = self.generation.load(Ordering::Acquire);
        Box::pin(async move {
            if pcm.is_empty() {
                return Ok(());
            }
            if !self.ensure_started() {
                return self.fallback.play_24k(pcm).await;
            }
            // Linear-interpolated 2:1 upsample (24 kHz -> 48 kHz f32).
            let mut buf = Vec::with_capacity(pcm.len() * 2);
            {
                let mut guard = self.engine.lock().unwrap();
                let Some(engine) = guard.as_mut() else {
                    return Ok(());
                };
                let mut prev = engine.prev_out;
                const SCALE: f32 = 1.0 / 32768.0;
                for &sample in &pcm {
                    let cur = f32::from(sample) * SCALE;
                    buf.push((prev + cur) * 0.5);
                    buf.push(cur);
                    prev = cur;
                }
                engine.prev_out = prev;
            }
            let mut offset = 0usize;
            while offset < buf.len() {
                if self.generation.load(Ordering::Acquire) != generation {
                    return Ok(());
                }
                let written = {
                    let guard = self.engine.lock().unwrap();
                    let Some(engine) = guard.as_ref() else {
                        return Ok(());
                    };
                    self.shared.playing.store(true, Ordering::Release);
                    unsafe {
                        deskdive_vpio_write_48k(
                            engine.raw,
                            buf.as_ptr().add(offset),
                            (buf.len() - offset) as u32,
                        ) as usize
                    }
                };
                offset += written;
                if offset < buf.len() {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            }
            Ok(())
        })
    }

    fn flush_playback(&self) -> BoxFuture<'_, Result<(), AudioError>> {
        Box::pin(async {
            self.generation.fetch_add(1, Ordering::AcqRel);
            if self.using_fallback.load(Ordering::Acquire) {
                return self.fallback.flush_playback().await;
            }
            if let Some(engine) = self.engine.lock().unwrap().as_mut() {
                engine.prev_out = 0.0;
                self.shared.playing.store(false, Ordering::Release);
                unsafe {
                    deskdive_vpio_flush(engine.raw);
                }
                self.shared.drained.notify_waiters();
            }
            Ok(())
        })
    }

    fn is_playing(&self) -> bool {
        if self.using_fallback.load(Ordering::Acquire) {
            return self.fallback.is_playing();
        }
        self.engine
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|engine| unsafe { deskdive_vpio_is_playing(engine.raw) })
    }

    fn wait_playback_drained(&self) -> BoxFuture<'static, ()> {
        if self.using_fallback.load(Ordering::Acquire) {
            return self.fallback.wait_playback_drained();
        }
        let shared = self.shared.clone();
        Box::pin(async move {
            let notified = shared.drained.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if !shared.playing.load(Ordering::Acquire) {
                return;
            }
            notified.await;
        })
    }

    fn has_hardware_aec(&self) -> bool {
        !self.using_fallback.load(Ordering::Acquire)
    }
}
