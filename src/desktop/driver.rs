//! Native drivers speak physical pixels. This module owns observation identity,
//! serialization of primitives, and the lifetime of synthetic inputs.

use std::{
    collections::VecDeque,
    sync::{
        Mutex,
        atomic::{AtomicI32, AtomicU64, Ordering},
    },
    time::Duration,
};

use super::*;

const HISTORY_LEN: usize = 16;

pub(super) trait Driver: Clone + Send + Sync + 'static {
    fn core(&self) -> &DesktopCore;
    fn monitors(&self) -> Result<Vec<MonitorInfo>, DesktopError>;
    fn capture(&self, bounds: Rect) -> Result<RgbaImage, DesktopError>;
    fn active_window(&self) -> Result<Option<WindowInfo>, DesktopError>;
    fn pointer(&self) -> Result<Option<(i32, i32, bool, bool)>, DesktopError>;
    fn move_to(&self, x: i32, y: i32) -> Result<(), DesktopError>;
    fn button(&self, button: MouseButton, pressed: bool) -> Result<(), DesktopError>;
    fn click_count(&self, _count: u8) {}
    fn wheel(&self, delta: i32) -> Result<(), DesktopError>;
    fn key(&self, key: &str, pressed: bool) -> Result<(), DesktopError>;
    fn type_text(&self, text: &str) -> impl Future<Output = Result<(), DesktopError>> + Send;
    fn input_events(&self) -> BoxStream<'static, Result<InputEvent, DesktopError>>;
    fn caps(&self) -> Capabilities;
    fn capture_backend(&self) -> Option<&'static str> {
        None
    }
    fn record(&self, _primitive: Primitive) {}
}

pub(super) async fn type_chars(
    text: &str,
    mut send: impl FnMut(char) -> Result<(), DesktopError>,
) -> Result<(), DesktopError> {
    for ch in text.chars() {
        send(ch)?;
        tokio::task::yield_now().await;
    }
    Ok(())
}

#[derive(Default)]
pub(super) struct DesktopCore {
    history: Mutex<VecDeque<Observation>>,
    sequence: AtomicU64,
    actions: tokio::sync::Mutex<()>,
    interrupt: Mutex<CancellationToken>,
    held: Mutex<Vec<Held>>,
    scroll: AtomicI32,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Held {
    Button(MouseButton),
    Key(String),
}

impl Held {
    fn send(&self, driver: &impl Driver, down: bool) -> Result<(), DesktopError> {
        match self {
            Self::Button(b) => driver.button(*b, down),
            Self::Key(k) => driver.key(k, down),
        }
    }
}

impl DesktopCore {
    pub(super) fn wheel(&self, delta: i32) {
        self.scroll.fetch_add(delta, Ordering::Relaxed);
    }

    pub(super) fn observations(&self) -> Vec<Observation> {
        self.history.lock().unwrap().iter().cloned().collect()
    }

    pub(super) fn held(&self) -> Vec<Held> {
        self.held.lock().unwrap().clone()
    }

    fn release(&self, driver: &impl Driver) -> Result<(), DesktopError> {
        let mut held = self.held.lock().unwrap();
        let mut error = None;
        // Release in reverse press order. A failed release must not strand the
        // other inputs, and stays tracked for a subsequent release attempt.
        for i in (0..held.len()).rev() {
            match held[i].send(driver, false) {
                Ok(()) => {
                    held.remove(i);
                }
                Err(e) => error = Some(e),
            }
        }
        driver.click_count(0);
        error.map_or(Ok(()), Err)
    }

    fn resolve(&self, id: u64, monitors: &[MonitorInfo]) -> Result<Rect, DesktopError> {
        let mut history = self.history.lock().unwrap();
        history.retain(|o| o.monitors == monitors);
        history
            .iter()
            .find(|o| o.observation_id == id)
            .map(|o| o.bounds)
            .ok_or(DesktopError::StaleObservation(id))
    }
}

fn observe(driver: &impl Driver, request: CaptureRequest) -> Result<Observation, DesktopError> {
    let monitors = driver.monitors()?;
    let bounds = CoordinateMapper::new(monitors.clone())?.bounds(request.monitor_id.as_deref())?;
    let (w, h) = request.max_size.unwrap_or((bounds.width, bounds.height));
    if w == 0 || h == 0 {
        return Err(DesktopError::InvalidInput(format!("max_size {w}x{h}")));
    }

    let frame = driver.capture(bounds)?;
    let captured_at = Instant::now();
    let active_window = driver.active_window()?;
    if frame.dimensions() != (bounds.width, bounds.height) || monitors != driver.monitors()? {
        return Err(DesktopError::Backend("capture geometry".into()));
    }
    let pointer = driver.pointer()?.and_then(|(x, y, left, right)| {
        Some(PointerState {
            point: NormPoint::from_pixel(bounds, x, y).ok()?,
            left,
            right,
            scroll: driver.core().scroll.swap(0, Ordering::Relaxed),
        })
    });
    let frame = if frame.width() > w || frame.height() > h {
        let scale =
            (f64::from(w) / f64::from(frame.width())).min(f64::from(h) / f64::from(frame.height()));
        let scaled = |n| (f64::from(n) * scale).round().max(1.0) as u32;
        let (fw, fh) = frame.dimensions();
        crate::models::brain::media::downscale_rgba_roi(
            &frame,
            (0, 0, fw, fh),
            scaled(fw).min(fw),
            scaled(fh).min(fh),
        )
    } else {
        frame
    };
    let core = driver.core();
    let mut history = core.history.lock().unwrap();
    let obs = Observation {
        observation_id: core.sequence.fetch_add(1, Ordering::Relaxed) + 1,
        captured_at,
        bounds,
        frame: Arc::new(frame),
        monitors,
        active_window,
        pointer,
    };
    history.retain(|o| o.monitors == obs.monitors);
    if history.len() == HISTORY_LEN {
        history.pop_front();
    }
    history.push_back(obs.clone());
    Ok(obs)
}

/// Drop runs on task abort too, including while a drag is asleep between samples.
struct Action<'a, D: Driver> {
    driver: &'a D,
    token: CancellationToken,
    interrupted: CancellationToken,
    armed: bool,
}

impl<D: Driver> Drop for Action<'_, D> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.driver.core().release(self.driver);
        }
    }
}

impl<D: Driver> Action<'_, D> {
    fn check(&self) -> Result<(), DesktopError> {
        if self.token.is_cancelled() || self.interrupted.is_cancelled() {
            Err(DesktopError::Cancelled)
        } else {
            Ok(())
        }
    }

    fn set(&self, input: Held, pressed: bool) -> Result<(), DesktopError> {
        let mut held = self.driver.core().held.lock().unwrap();
        self.check()?;
        if pressed {
            if held.contains(&input) {
                return Err(DesktopError::InvalidInput(format!("duplicate {input:?}")));
            }
            input.send(self.driver, true)?;
            held.push(input);
        } else {
            input.send(self.driver, false)?;
            held.retain(|v| v != &input);
        }
        Ok(())
    }

    fn resolve_current(&self, id: u64) -> Result<Rect, DesktopError> {
        self.driver.core().resolve(id, &self.driver.monitors()?)
    }

    fn motion(&self, point: (i32, i32)) -> Result<(), DesktopError> {
        self.check()?;
        self.driver.move_to(point.0, point.1)?;
        crate::models::motor::telemetry::record_first_motion();
        Ok(())
    }

    async fn wait_until(&self, deadline: Instant) -> Result<(), DesktopError> {
        tokio::select! {
            biased;
            _ = self.token.cancelled() => Err(DesktopError::Cancelled),
            _ = self.interrupted.cancelled() => Err(DesktopError::Cancelled),
            _ = tokio::time::sleep_until(deadline) => Ok(()),
        }
    }

    async fn glide_to(
        &self,
        id: u64,
        target: (i32, i32),
        monitors: &[MonitorInfo],
    ) -> Result<(), DesktopError> {
        let Some((x, y, ..)) = self.driver.pointer()? else {
            return self.motion(target);
        };
        if (x, y) == target {
            return Ok(());
        }
        let dx = f64::from(target.0) - f64::from(x);
        let dy = f64::from(target.1) - f64::from(y);
        if dx.hypot(dy) <= 3.0 {
            return self.motion(target);
        }
        self.travel(id, (x, y), target, monitors).await
    }

    async fn travel(
        &self,
        id: u64,
        from: (i32, i32),
        to: (i32, i32),
        monitors: &[MonitorInfo],
    ) -> Result<(), DesktopError> {
        if from == to {
            return Ok(());
        }
        let dx = f64::from(to.0) - f64::from(from.0);
        let dy = f64::from(to.1) - f64::from(from.1);
        let duration_ms = (90.0 + 0.20 * dx.hypot(dy)).clamp(90.0, 220.0).round() as u64;
        let steps = (duration_ms * 60).div_ceil(1000).max(1);
        let started = Instant::now();
        let mut last = from;
        for i in 1..=steps {
            // Anchor every sample to the start so a slow backend never accumulates delay.
            let nanos = u128::from(duration_ms) * 1_000_000 * u128::from(i) / u128::from(steps);
            let deadline = started + Duration::from_nanos(nanos as u64);
            if i < steps && Instant::now() > deadline {
                continue;
            }
            self.wait_until(deadline).await?;
            if i == steps {
                break;
            }

            let t = i as f64 / steps as f64;
            let eased = 1.0 - (1.0 - t).powi(2);
            let point = (
                (f64::from(from.0) + dx * eased).round() as i32,
                (f64::from(from.1) + dy * eased).round() as i32,
            );
            if point == last || point == to {
                continue;
            }
            if !monitors.is_empty() && !monitors.iter().any(|m| m.bounds.contains(point.0, point.1))
            {
                continue;
            }
            self.motion(point)?;
            last = point;
        }
        // The display layout may have changed while this action was asleep.
        self.resolve_current(id)?;
        self.motion(to)
    }

    async fn run(&self, id: u64, p: &Primitive) -> Result<(), DesktopError> {
        self.check()?;
        let monitors = self.driver.monitors()?;
        let bounds = self.driver.core().resolve(id, &monitors)?;
        match p {
            Primitive::Move { point } => self.motion(point.to_pixel(bounds)?)?,
            Primitive::Press { button } => self.set(Held::Button(*button), true)?,
            Primitive::Release { button } => self.set(Held::Button(*button), false)?,
            Primitive::Click {
                point,
                button,
                count,
            } => {
                if *count == 0 {
                    return Err(DesktopError::InvalidInput("count=0".into()));
                }
                self.glide_to(id, point.to_pixel(bounds)?, &monitors)
                    .await?;
                tokio::task::yield_now().await;
                self.check()?;
                self.resolve_current(id)?;
                for i in 1..=*count {
                    if i > 1 {
                        self.wait_until(Instant::now() + Duration::from_millis(50))
                            .await?;
                        self.resolve_current(id)?;
                    }
                    self.driver.click_count(i);
                    self.set(Held::Button(*button), true)?;
                    self.set(Held::Button(*button), false)?;
                }
                self.driver.click_count(0);
            }
            Primitive::Drag { from, to, button } => {
                let from = from.to_pixel(bounds)?;
                let to = to.to_pixel(bounds)?;
                self.motion(from)?;
                self.set(Held::Button(*button), true)?;
                self.travel(id, from, to, &monitors).await?;
                self.set(Held::Button(*button), false)?;
            }
            Primitive::Scroll { target, delta } => {
                self.glide_to(id, target.to_pixel(bounds)?, &monitors)
                    .await?;
                tokio::task::yield_now().await;
                self.check()?;
                self.resolve_current(id)?;
                for i in 0..delta.unsigned_abs() {
                    if i > 0 {
                        self.wait_until(Instant::now() + Duration::from_millis(12))
                            .await?;
                        self.resolve_current(id)?;
                    }
                    self.check()?;
                    self.driver.wheel(delta.signum())?;
                    self.driver.core().wheel(delta.signum());
                }
            }
            Primitive::Key { chord } => {
                if chord.is_empty() || chord.iter().any(String::is_empty) {
                    return Err(DesktopError::InvalidInput("chord".into()));
                }
                for key in chord {
                    self.set(Held::Key(key.clone()), true)?;
                    tokio::task::yield_now().await;
                }
                for key in chord.iter().rev() {
                    self.set(Held::Key(key.clone()), false)?;
                }
            }
            Primitive::Text(text) => {
                tokio::select! {
                    biased;
                    _ = self.token.cancelled() => return Err(DesktopError::Cancelled),
                    _ = self.interrupted.cancelled() => return Err(DesktopError::Cancelled),
                    result = self.driver.type_text(text) => result?,
                }
            }
        }
        self.check()
    }
}

impl<D: Driver> DesktopBackend for D {
    fn observe(&self, request: CaptureRequest) -> BoxFuture<'_, Result<Observation, DesktopError>> {
        let driver = self.clone();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || observe(&driver, request))
                .await
                .map_err(|e| DesktopError::Backend(e.to_string()))?
        })
    }

    fn apply(
        &self,
        observation_id: u64,
        primitive: Primitive,
        token: CancellationToken,
    ) -> BoxFuture<'_, Result<Receipt, DesktopError>> {
        let core = self.core();
        let interrupted = core.interrupt.lock().unwrap().clone();
        Box::pin(async move {
            let _serial = core.actions.lock().await;
            let started_at = Instant::now();
            let mut action = Action {
                driver: self,
                token,
                interrupted,
                armed: true,
            };
            let result = action.run(observation_id, &primitive).await;
            action.armed = false;
            if let Err(e) = result {
                core.release(self)?;
                return Err(e);
            }
            self.record(primitive);
            Ok(Receipt {
                observation_id,
                started_at,
                completed_at: Instant::now(),
            })
        })
    }

    fn events(&self) -> BoxStream<'static, Result<InputEvent, DesktopError>> {
        self.input_events()
    }

    fn release_all_inputs(&self) -> BoxFuture<'_, Result<(), DesktopError>> {
        Box::pin(async move {
            std::mem::take(&mut *self.core().interrupt.lock().unwrap()).cancel();
            self.core().release(self)
        })
    }

    fn capabilities(&self) -> Capabilities {
        self.caps()
    }

    fn capture_backend(&self) -> Option<&'static str> {
        Driver::capture_backend(self)
    }
}
