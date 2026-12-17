//! Single owner for native windows. Present/hide/restore acknowledgements are
//! sent only after the platform call completes, including server round trips.

use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};
use tiny_skia::Pixmap;
use tokio::sync::{broadcast, oneshot};

use super::{render::Renderer, *};

#[cfg(test)]
mod tests;

mod animation;
pub(super) use animation::Cues;
use animation::{Animation, Canvas, FRAME, FeedbackInbox};

const LAYOUT_SETTLE: Duration = Duration::from_millis(250);

type ResultOf<T> = Result<T, OverlayError>;

pub(super) struct DrawUpdate<'a> {
    pub canvas: Option<&'a Pixmap>,
    pub pill: &'a Pixmap,
    pub workspace: Rect,
    pub pill_bounds: Rect,
    /// Local Canvas pixels. None denotes a complete upload.
    pub damage: Option<&'a [Rect]>,
    pub pill_dirty: bool,
    pub pill_damage: Option<Rect>,
}

pub(super) trait Surfaces {
    #[cfg(target_os = "linux")]
    fn set_visibility_hook(&mut self, _hook: crate::desktop::x11::HideHook) -> ResultOf<()> {
        Ok(())
    }
    /// Server-clock barrier for input generated before a changed layout.
    fn presentation_time(&mut self) -> ResultOf<Option<u32>> {
        Ok(None)
    }
    fn capture_strategy(&self) -> ResultOf<CaptureStrategy> {
        Ok(if self.capture_excluded()? {
            CaptureStrategy::Native
        } else {
            CaptureStrategy::Hide
        })
    }
    fn pointer_position(&self) -> ResultOf<Option<(i32, i32)>> {
        Ok(None)
    }
    /// Full-frame backends still display discrete cues but cannot cheaply
    /// track a moving pointer or animate a fade on the Canvas.
    fn supports_partial_canvas_updates(&self) -> bool {
        false
    }
    fn supports_transient_canvas(&self) -> bool {
        false
    }
    fn pill_scale(&self) -> ResultOf<f32> {
        Ok(1.)
    }
    fn draw_update(&mut self, update: DrawUpdate<'_>) -> ResultOf<()> {
        let _ = (update.damage, update.pill_dirty, update.pill_damage);
        self.draw(
            update.canvas,
            update.pill,
            update.workspace,
            update.pill_bounds,
        )
    }

    fn capture_excluded(&self) -> ResultOf<bool> {
        Ok(false)
    }
    fn workspace(&self) -> ResultOf<Rect>;
    /// The physical display hosting the Pill. Defaults to the whole
    /// workspace; platforms with several displays report the primary one
    /// so docking never lands in dead space between displays.
    fn pill_dock(&self) -> ResultOf<Rect> {
        self.workspace()
    }
    /// Extra backing pixels reserved below display cutouts or the menu bar
    /// above `pill_dock()`.
    fn pill_top_inset(&self) -> ResultOf<u32> {
        Ok(0)
    }
    fn draw(
        &mut self,
        canvas: Option<&Pixmap>,
        pill: &Pixmap,
        workspace: Rect,
        pill_bounds: Rect,
    ) -> ResultOf<()>;
    fn set_visible(&mut self, visible: bool) -> ResultOf<()>;
    fn set_editing(&mut self, editing: bool) -> ResultOf<()>;
    fn poll(&mut self) -> ResultOf<Vec<UiInput>>;
}

pub(super) enum UiInput {
    #[cfg(any(test, not(target_os = "linux")))]
    Click(i32, i32),
    #[cfg(target_os = "linux")]
    RootClick {
        local: (i32, i32),
        root: (i32, i32),
        time: u32,
        predates: bool,
    },
    Text(String),
    Backspace,
    Enter,
    Escape,
    FocusLost,
    Redraw,
}

#[derive(Clone)]
pub(super) struct Events(broadcast::Sender<Result<OverlayEvent, String>>);

impl Default for Events {
    fn default() -> Self {
        Self(broadcast::channel(64).0)
    }
}

impl Events {
    pub(super) fn send(&self, event: OverlayEvent) {
        let _ = self.0.send(Ok(event));
    }

    pub(super) fn stream(&self) -> BoxStream<'static, ResultOf<OverlayEvent>> {
        Box::pin(futures::stream::unfold(
            self.0.subscribe(),
            |mut rx| async move {
                let item = match rx.recv().await {
                    Ok(value) => value.map_err(OverlayError::Backend),
                    Err(broadcast::error::RecvError::Closed) => return None,
                    Err(error) => Err(OverlayError::Backend(error.to_string())),
                };
                Some((item, rx))
            },
        ))
    }
}

enum Command {
    Present(Scene, Option<HudContext>),
    Finish(Scene, HudContext),
    #[cfg(target_os = "linux")]
    ForceHide,
    #[cfg(target_os = "linux")]
    ForceRestore,
    Hide,
    Restore,
}

type Reply = Box<dyn FnOnce(ResultOf<()>) + Send>;
type Request = (Command, Reply);

#[cfg(target_os = "linux")]
fn visibility_hook(weak: std::sync::Weak<mpsc::Sender<Request>>) -> crate::desktop::x11::HideHook {
    // The registry must not keep the worker alive. The fallback runs on the
    // capture thread and needs a synchronous acknowledgement of the X sync.
    Arc::new(move |hide| {
        let sender = weak.upgrade().ok_or_else(|| closed().to_string())?;
        let (done, ack) = mpsc::sync_channel(1);
        let command = if hide {
            Command::ForceHide
        } else {
            Command::ForceRestore
        };
        sender
            .send((
                command,
                Box::new(move |result| {
                    let _ = done.send(result);
                }),
            ))
            .map_err(|_| closed().to_string())?;
        ack.recv()
            .map_err(|_| closed().to_string())?
            .map_err(|e| e.to_string())
    })
}

#[derive(Clone, Default)]
struct Shared {
    minimum_generation: Arc<AtomicU64>,
    feedback: Arc<Mutex<FeedbackInbox>>,
    diagnostics: Arc<Mutex<Option<(f32, CaptureStrategy)>>>,
}

pub struct NativeOverlay {
    requests: Option<Arc<mpsc::Sender<Request>>>,
    shared: Shared,
    events: Events,
    worker: Option<thread::JoinHandle<()>>,
}

fn closed() -> OverlayError {
    OverlayError::Unavailable("overlay thread".into())
}

impl NativeOverlay {
    pub fn new() -> ResultOf<Self> {
        Self::with_top_offset(DEFAULT_TOP_OFFSET)
    }

    pub fn with_top_offset(top_offset: u32) -> ResultOf<Self> {
        Self::with_options(HudOptions {
            top_offset,
            scale: None,
        })
    }

    pub fn with_options(options: HudOptions) -> ResultOf<Self> {
        #[cfg(target_os = "linux")]
        let create = x11::Windows::new;
        #[cfg(target_os = "windows")]
        let create = win32::Windows::new;
        #[cfg(target_os = "macos")]
        let create = macos::Panels::new;
        Self::start(create, options)
    }

    fn start<S: Surfaces + 'static>(
        create: fn() -> ResultOf<S>,
        options: HudOptions,
    ) -> ResultOf<Self> {
        let (ready, started) = mpsc::sync_channel(1);
        let (tx, rx) = mpsc::channel::<Request>();
        let tx = Arc::new(tx);
        #[cfg(target_os = "linux")]
        let weak = Arc::downgrade(&tx);
        let shared = Shared::default();
        let worker_state = shared.clone();
        let events = Events::default();
        let sink = events.clone();
        let worker = thread::Builder::new()
            .name("deskdive-overlay".into())
            .spawn(move || {
                let windows = match create() {
                    Ok(w) => w,
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                let mut hud = Hud::with_options(windows, sink.clone(), options, worker_state);
                #[cfg(target_os = "linux")]
                if let Err(e) = hud.windows.set_visibility_hook(visibility_hook(weak)) {
                    let _ = ready.send(Err(e));
                    return;
                }
                if ready.send(Ok(())).is_err() {
                    return;
                }
                let mut waiting = Vec::<Reply>::new();
                loop {
                    let request = rx.recv_timeout(Duration::from_millis(8));
                    if matches!(request, Err(mpsc::RecvTimeoutError::Disconnected)) {
                        break;
                    }
                    // Resolve pending clicks against the scene the person saw,
                    // before swapping review IDs or hiding the surfaces.
                    if let Err(e) = hud.poll() {
                        let _ = sink.0.send(Err(e.to_string()));
                        break;
                    }
                    if let Ok((command, done)) = request {
                        // Standalone callers use present() as a readiness barrier.
                        // Keep polling Stop while replacement controls settle.
                        let standalone = matches!(&command, Command::Present(_, None));
                        let result = hud.request(command);
                        if standalone
                            && result.is_ok()
                            && hud.mapped
                            && !hud.layout_settled(Instant::now())
                        {
                            waiting.push(done);
                        } else {
                            done(result);
                        }
                    }
                    if !waiting.is_empty() && hud.layout_settled(Instant::now()) {
                        for done in waiting.drain(..) {
                            done(Ok(()));
                        }
                    }
                }
                let _ = hud.windows.set_editing(false);
            })
            .map_err(|e| OverlayError::Unavailable(e.to_string()))?;
        started.recv().map_err(|_| closed())??;
        Ok(Self {
            requests: Some(tx),
            shared,
            events,
            worker: Some(worker),
        })
    }

    fn request(&self, command: Command) -> BoxFuture<'_, ResultOf<()>> {
        Box::pin(async move {
            let (done, ack) = oneshot::channel();
            self.requests
                .as_ref()
                .ok_or_else(closed)?
                .send((
                    command,
                    Box::new(move |result| {
                        let _ = done.send(result);
                    }),
                ))
                .map_err(|_| closed())?;
            ack.await.map_err(|_| closed())?
        })
    }
}

impl Drop for NativeOverlay {
    fn drop(&mut self) {
        self.requests.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Overlay for NativeOverlay {
    fn present(&self, scene: Scene) -> BoxFuture<'_, ResultOf<()>> {
        self.request(Command::Present(scene, None))
    }
    fn present_hud(&self, scene: Scene, context: HudContext) -> BoxFuture<'_, ResultOf<()>> {
        self.request(Command::Present(scene, Some(context)))
    }
    fn finish_hud(&self, scene: Scene, context: HudContext) -> BoxFuture<'_, ResultOf<()>> {
        self.request(Command::Finish(scene, context))
    }
    fn invalidate_feedback(&self, generation_id: u64) {
        // Do not wait for a busy inbox or the native presentation thread.
        self.shared
            .minimum_generation
            .fetch_max(generation_id.saturating_add(1), Ordering::Release);
    }
    fn feedback(&self, cue: HudCue) {
        if cue.generation_id < self.shared.minimum_generation.load(Ordering::Acquire) {
            return;
        }
        if let Ok(mut inbox) = self.shared.feedback.try_lock() {
            inbox.push(cue);
        }
    }
    fn hud_diagnostics(&self) -> Option<(f32, CaptureStrategy)> {
        *self.shared.diagnostics.lock().unwrap()
    }
    fn events(&self) -> BoxStream<'static, ResultOf<OverlayEvent>> {
        self.events.stream()
    }
    fn hide_for_capture(&self) -> BoxFuture<'_, ResultOf<()>> {
        self.request(Command::Hide)
    }
    fn restore_after_capture(&self) -> BoxFuture<'_, ResultOf<()>> {
        self.request(Command::Restore)
    }
}

struct PriorStop {
    local: Rect,
    screen: Rect,
    expires: Instant,
    presented_at: Option<u32>,
    replaced_at: Option<u32>,
    drained: bool,
}

struct Hud<S> {
    windows: S,
    events: Events,
    renderer: Renderer,
    scene: Option<Scene>,
    workspace: Rect,
    layout: Option<PillLayout>,
    hidden: usize,
    mapped: bool,
    pending_remap: bool,
    displayed: Option<layout::InteractiveLayout>,
    prior_stops: Vec<PriorStop>,
    confirm_armed_at: Option<Instant>,
    pill_presented_time: Option<u32>,
    confirm_presented_time: Option<u32>,
    desired_editing: bool,
    focused_editing: bool,
    // Local draft only. The accepted command lives in context.
    command: String,
    shared: Shared,
    context: HudContext,
    animation: Animation,
    canvas: Option<Canvas>,
    pill: Option<Pixmap>,
    pill_frame: Option<Pixmap>,
    started: Instant,
    next_frame: Instant,
    transient: bool,
    live: bool,
    retired: bool,
    deferred: bool,
    captures: Vec<bool>,
    countdown: Option<String>,
    answered: Option<u64>,
    options: HudOptions,
}

impl<S: Surfaces> Hud<S> {
    #[cfg(test)]
    fn new(windows: S, events: Events) -> Self {
        Self::with_top_offset(windows, events, DEFAULT_TOP_OFFSET)
    }

    #[cfg(test)]
    fn with_top_offset(windows: S, events: Events, top_offset: u32) -> Self {
        Self::with_options(
            windows,
            events,
            HudOptions {
                top_offset,
                scale: None,
            },
            Shared::default(),
        )
    }

    fn with_options(windows: S, events: Events, options: HudOptions, shared: Shared) -> Self {
        Self {
            windows,
            events,
            renderer: Renderer::new(),
            scene: None,
            workspace: Rect {
                x: 0,
                y: 0,
                width: 0,
                height: 0,
            },
            layout: None,
            hidden: 0,
            mapped: false,
            pending_remap: false,
            displayed: None,
            prior_stops: Vec::new(),
            confirm_armed_at: None,
            pill_presented_time: None,
            confirm_presented_time: None,
            desired_editing: false,
            focused_editing: false,
            command: String::new(),
            countdown: None,
            answered: None,
            options,
            shared,
            context: HudContext::default(),
            animation: Animation::default(),
            canvas: None,
            pill: None,
            pill_frame: None,
            started: Instant::now(),
            next_frame: Instant::now(),
            transient: false,
            live: false,
            retired: false,
            deferred: false,
            captures: vec![],
        }
    }

    fn request(&mut self, command: Command) -> ResultOf<()> {
        match command {
            Command::Present(scene, context) => {
                let live = context.is_some();
                let context = context.unwrap_or_default();
                let reset =
                    !live || !self.live || self.context.generation_id != context.generation_id;
                self.live = live;
                self.retired = false;
                self.accept_pending(context.generation_id);
                if reset || self.scene.as_ref().is_none_or(|old| old.pill != scene.pill) {
                    self.animation = Animation::default();
                }
                self.context = context;
                self.present(scene, true)
            }
            Command::Finish(scene, context) => {
                self.retired = false;
                self.accept_pending(self.context.generation_id);
                self.animation.finish_turn();
                self.shared
                    .feedback
                    .lock()
                    .unwrap()
                    .drain(context.generation_id);
                self.context = context;
                self.present(scene, true)
            }
            Command::Hide => {
                let strategy = self.windows.capture_strategy()?;
                self.record_strategy(strategy);
                let hide = strategy == CaptureStrategy::Hide;
                self.captures.push(hide);
                if hide {
                    self.hide()?;
                }
                Ok(())
            }
            Command::Restore => {
                if self
                    .captures
                    .pop()
                    .unwrap_or(self.deferred || self.pending_remap || self.hidden > 0)
                {
                    self.restore()?;
                }
                Ok(())
            }
            #[cfg(target_os = "linux")]
            Command::ForceHide => {
                self.record_strategy(CaptureStrategy::Hide);
                self.hide()
            }
            #[cfg(target_os = "linux")]
            Command::ForceRestore => self.restore(),
        }
    }

    fn record_strategy(&self, strategy: CaptureStrategy) {
        if let Some(layout) = &self.layout {
            *self.shared.diagnostics.lock().unwrap() = Some((layout.scale, strategy));
        }
    }

    fn set_mapped(&mut self, visible: bool) -> ResultOf<()> {
        if self.mapped != visible {
            self.windows.set_visible(visible)?;
            self.mapped = visible;
        }
        Ok(())
    }

    fn set_focus(&mut self, editing: bool) -> ResultOf<()> {
        if self.focused_editing != editing {
            self.windows.set_editing(editing)?;
            self.focused_editing = editing;
        }
        Ok(())
    }

    fn hide(&mut self) -> ResultOf<()> {
        if self.hidden == 0 && self.mapped {
            self.set_focus(false)?;
            self.set_mapped(false)?;
        }
        self.hidden += 1;
        Ok(())
    }

    fn remap(&mut self) -> ResultOf<()> {
        self.pending_remap = true;
        self.set_mapped(true)?;
        self.pending_remap = false;
        Ok(())
    }

    fn layout_settled(&self, now: Instant) -> bool {
        self.confirm_ready(now) && self.prior_stops.iter().all(|p| now >= p.expires)
    }

    fn confirm_ready(&self, now: Instant) -> bool {
        self.confirm_armed_at.is_none_or(|until| now >= until)
    }

    /// Commit only what the user can see. Hidden or failed frames cannot
    /// move the input barrier or grant keyboard focus.
    fn acknowledge_layout(&mut self) -> ResultOf<()> {
        if self.hidden != 0 || !self.mapped || self.pending_remap || self.deferred {
            return Ok(());
        }
        let next = self
            .layout
            .as_ref()
            .unwrap()
            .interactive(&self.scene.as_ref().unwrap().pill);
        if self.displayed != Some(next) {
            let old_presented_at = self.pill_presented_time;
            self.pill_presented_time = self.windows.presentation_time()?;
            let now = Instant::now();
            let until = now + LAYOUT_SETTLE;
            if let Some((local, screen)) = self.displayed.and_then(|old| old.stop) {
                if self.prior_stops.len() == 8 {
                    self.prior_stops.remove(0);
                }
                self.prior_stops.push(PriorStop {
                    local,
                    screen,
                    expires: if Some((local, screen)) == next.stop {
                        now
                    } else {
                        until
                    },
                    presented_at: old_presented_at,
                    replaced_at: self.pill_presented_time,
                    drained: false,
                });
            }
            if next.confirm.is_none() {
                self.confirm_armed_at = None;
                self.confirm_presented_time = None;
            } else if self
                .displayed
                .is_none_or(|old| old.confirm != next.confirm || old.review_id != next.review_id)
            {
                self.confirm_armed_at = Some(until);
                self.confirm_presented_time = self.pill_presented_time;
            }
            self.displayed = Some(next);
        }
        self.set_focus(self.desired_editing)
    }

    fn restore(&mut self) -> ResultOf<()> {
        self.hidden = self.hidden.saturating_sub(1);
        if self.hidden != 0 || self.scene.is_none() {
            return Ok(());
        }
        // Expire transient marks against the current clock while still
        // unmapped. Canvas::update repairs only the affected regions.
        let now = Instant::now();
        let full = self.deferred;
        let retired = self.retire_cues();
        self.pending_remap = true;
        if full || self.animation.active() || retired {
            self.deferred = true;
            self.paint(now, full || retired, full, false)?;
        }
        self.deferred = false;
        self.remap()?;
        self.acknowledge_layout()
    }

    fn accept_pending(&mut self, generation: u64) -> bool {
        let pending = self.shared.feedback.lock().unwrap().drain(generation);
        let Some(scene) = &self.scene else {
            return false;
        };
        let mut repaint = false;
        for cue in pending {
            repaint |= matches!(
                cue.kind,
                HudCueKind::Partial(_) | HudCueKind::Phase(_) | HudCueKind::ActionFinished
            );
            self.animation.accept(
                &scene.pill,
                cue,
                self.windows.supports_partial_canvas_updates(),
            );
        }
        repaint
    }

    fn layout(&self, scene: &Scene) -> ResultOf<PillLayout> {
        let dock = self.windows.pill_dock()?;
        let mut options = self.options;
        options.top_offset = options
            .top_offset
            .saturating_add(self.windows.pill_top_inset()?);
        if options.scale.is_none() {
            options.scale = Some(self.windows.pill_scale()?);
        }
        Ok(if self.live {
            PillLayout::live(scene, dock, options)
        } else {
            PillLayout::with_options(scene, dock, options)
        })
    }

    fn present(&mut self, scene: Scene, authoritative: bool) -> ResultOf<()> {
        let workspace = self.windows.workspace()?;
        let layout = self.layout(&scene)?;
        let transient = self.windows.supports_transient_canvas();

        let full = workspace != self.workspace
            || transient != self.transient
            || self.scene.as_ref().is_none_or(|old| {
                (!scene.shapes.is_empty() && old.bounds != scene.bounds)
                    || old.shapes != scene.shapes
            });
        if full {
            if let Some(canvas) = &mut self.canvas {
                canvas.reset(&mut self.renderer, &scene, workspace)?;
            } else {
                self.canvas = Some(Canvas::new(self.renderer.annotations(&scene, workspace)?));
            }
        }
        if authoritative {
            self.desired_editing = scene.pill == PillState::Editing;
            if !self.desired_editing {
                self.command.clear();
            }
        }
        if !matches!(scene.pill, PillState::Reviewing(_)) {
            self.answered = None;
        }
        let now = Instant::now();
        self.countdown = scene.pill.countdown(now);
        self.transient = transient;
        self.workspace = workspace;
        self.layout = Some(layout);
        self.scene = Some(scene);
        self.next_frame = now + FRAME;
        let upload_canvas = full || self.deferred;
        // The retained pixels may already differ from the server's copy.
        // Clear this flag only once the entire presentation has succeeded.
        self.deferred = true;
        if self.hidden == 0 {
            self.pending_remap |= !self.mapped;
            self.paint(now, true, upload_canvas, false)?;
            self.deferred = false;
            if !self.mapped || self.pending_remap {
                self.remap()?;
            }
            self.acknowledge_layout()?;
        }
        Ok(())
    }

    fn retire_cues(&mut self) -> bool {
        let minimum = self.shared.minimum_generation.load(Ordering::Acquire);
        if !self.live || self.retired || self.context.generation_id >= minimum {
            return false;
        }
        self.retired = true;
        self.shared.feedback.lock().unwrap().drain(minimum);
        self.animation = Animation::default();
        self.context.command = None;
        self.context.review_target = None;
        true
    }

    fn paint(&mut self, now: Instant, repaint: bool, full: bool, pulse: bool) -> ResultOf<()> {
        let repaint = self.retire_cues() || self.animation.expire_phase(now) || repaint;
        let state = &self.scene.as_ref().unwrap().pill;
        let layout = self.layout.as_ref().unwrap();
        if repaint {
            let text = match state {
                PillState::Editing => self.command.as_str(),
                PillState::Running => self.context.command.as_deref().unwrap_or_default(),
                PillState::Listening => &self.animation.partial,
                _ => "",
            };
            self.pill = Some(
                self.renderer
                    .pill(state, layout, text, self.animation.phase())?,
            );
            self.pill_frame = None;
        }
        let partial = self.windows.supports_partial_canvas_updates();
        let mut cues = self.animation.cues(now, partial);
        if !self.live || !self.transient {
            cues = Cues::default();
        }
        if self.live && !self.retired && self.transient && partial && *state == PillState::Running {
            cues.pointer = self.windows.pointer_position().unwrap_or_default();
        }
        if matches!(state, PillState::Reviewing(_)) {
            cues.target = self.context.review_target.map(|t| (t, 1.));
        }
        let canvas = self.canvas.as_mut().unwrap();
        let damage = canvas.update(&mut self.renderer, cues, self.workspace, layout);
        let pill = self.pill.as_ref().unwrap();
        let pill_out = if pulse {
            render::breathe_into(
                &mut self.pill_frame,
                pill,
                layout,
                *state == PillState::Listening,
                now.saturating_duration_since(self.started).as_secs_f32(),
            )
        } else {
            pill
        };
        if full || repaint || pulse || !damage.is_empty() {
            self.windows.draw_update(DrawUpdate {
                canvas: (full || !damage.is_empty()).then_some(&canvas.pixels),
                damage: (!full).then_some(&damage),
                workspace: self.workspace,
                pill_bounds: layout.bounds,
                pill: pill_out,
                pill_dirty: repaint || pulse,
                pill_damage: (pulse && !repaint).then_some(layout.orb),
            })?;
        }
        Ok(())
    }

    fn finish_edit(&mut self) -> ResultOf<String> {
        self.desired_editing = false;
        self.set_focus(false)?;
        Ok(std::mem::take(&mut self.command))
    }

    fn emit(&mut self, event: OverlayEvent) -> ResultOf<()> {
        match event {
            OverlayEvent::ConfirmClicked(id) | OverlayEvent::CancelClicked(id) => {
                if self.answered == Some(id) {
                    return Ok(());
                }
                self.answered = Some(id);
            }
            OverlayEvent::StopClicked => {
                // A disappearing focus target must never swallow Stop.
                let result = self.finish_edit();
                self.events.send(event);
                return result.map(drop);
            }
            OverlayEvent::BeginEdit if self.desired_editing => return Ok(()),
            _ => {}
        }
        self.events.send(event);
        Ok(())
    }

    fn click(
        &mut self,
        state: &PillState,
        local: (i32, i32),
        root: Option<(i32, i32)>,
        time: Option<u32>,
        queued_before_marker: bool,
    ) -> ResultOf<()> {
        let Some(layout) = &self.layout else {
            return Ok(());
        };
        let now = Instant::now();
        let delta_ms = time
            .zip(self.pill_presented_time)
            .map(|(e, p)| e.wrapping_sub(p) as i32);
        let predates = queued_before_marker || delta_ms.is_some_and(|d| d < 0);
        let confirm_settled = match (time, self.confirm_presented_time) {
            (Some(event), Some(presented)) => {
                !predates
                    && (event.wrapping_sub(presented) as i32) >= LAYOUT_SETTLE.as_millis() as i32
                    && self.confirm_ready(now)
            }
            _ => !predates && self.confirm_ready(now),
        };
        let hits_stop = |(button, screen): (Rect, Rect)| match root {
            Some((x, y)) => screen.contains(x, y) && button.contains(local.0, local.1),
            None => button.contains(local.0, local.1),
        };
        let old_stop = self.prior_stops.iter().any(|prior| {
            let eligible = match time.zip(prior.replaced_at) {
                Some((e, r)) => {
                    let d = e.wrapping_sub(r) as i32;
                    let before_replace = d < 0
                        || (queued_before_marker
                            && prior.replaced_at == self.pill_presented_time
                            && d == 0);
                    let after_present = prior
                        .presented_at
                        .is_none_or(|p| (e.wrapping_sub(p) as i32) >= 0);
                    before_replace && after_present
                }
                None => now < prior.expires,
            };
            eligible && hits_stop((prior.local, prior.screen))
        });
        let current = self.displayed == Some(layout.interactive(state));
        let displayed_stop =
            !current && !predates && self.displayed.and_then(|d| d.stop).is_some_and(hits_stop);
        // A queued X11 event carries both origins. Never authorize a
        // confirmation if its local coordinates belong to a different frame.
        let point = root.map_or(local, |(x, y)| {
            (
                x.saturating_sub(layout.bounds.x),
                y.saturating_sub(layout.bounds.y),
            )
        });
        let event = layout.hit_test(state, point.0, point.1, now);
        let stationary_stop_screen = root.is_some_and(|(x, y)| {
            self.prior_stops.iter().any(|prior| {
                prior.replaced_at == self.pill_presented_time
                    && prior.screen.contains(x, y)
                    && prior
                        .presented_at
                        .zip(time)
                        .is_none_or(|(p, e)| (e.wrapping_sub(p) as i32) >= 0)
            })
        });
        let current_stop = current
            && point == local
            && event == Some(OverlayEvent::StopClicked)
            && (!predates || stationary_stop_screen);
        if old_stop || displayed_stop || current_stop {
            return self.emit(OverlayEvent::StopClicked);
        }
        if self.hidden != 0
            || predates
            || point != local
            || !current
            || self.deferred
            || self.retired
            || !self.mapped
        {
            return Ok(());
        }
        if matches!(event, Some(OverlayEvent::ConfirmClicked(_))) && !confirm_settled {
            return Ok(());
        }
        if let Some(event) = event {
            self.emit(event)?;
        }
        Ok(())
    }

    fn poll(&mut self) -> ResultOf<()> {
        let inputs = self.windows.poll()?;
        let retired = self.retire_cues();
        let Some(scene) = &self.scene else {
            return Ok(());
        };
        let state = scene.pill.clone();
        let now = Instant::now();
        let countdown = state.countdown(now);
        let mut repaint = retired || self.countdown != countdown;
        if let PillState::Reviewing(prompt) = &state
            && now >= prompt.deadline
        {
            self.emit(OverlayEvent::CancelClicked(prompt.review_id))?;
        }
        // Input coordinates are local to the bitmap visible at collection.
        // Commit any DPI/dock change once, after resolving this whole batch.
        let mut redraw = false;
        for input in inputs {
            match input {
                UiInput::Redraw => redraw = true,
                #[cfg(any(test, not(target_os = "linux")))]
                UiInput::Click(x, y) => {
                    self.click(&state, (x, y), None, None, false)?;
                }
                #[cfg(target_os = "linux")]
                UiInput::RootClick {
                    local,
                    root,
                    time,
                    predates,
                } => {
                    self.click(&state, local, Some(root), Some(time), predates)?;
                }
                _ if self.hidden != 0 => {}
                _ if self.desired_editing && !self.focused_editing => {}
                UiInput::Text(s) if self.desired_editing => {
                    self.command.extend(s.chars().filter(|c| !c.is_control()));
                    repaint = true;
                }
                UiInput::Backspace if self.desired_editing => {
                    self.command.pop();
                    repaint = true;
                }
                UiInput::Enter if self.desired_editing && !self.command.trim().is_empty() => {
                    let command = self.finish_edit()?;
                    self.emit(OverlayEvent::SubmitCommand(command))?;
                    repaint = true;
                }
                UiInput::Escape | UiInput::FocusLost if self.desired_editing => {
                    self.finish_edit()?;
                    self.emit(OverlayEvent::CancelEdit)?;
                    repaint = true;
                }
                UiInput::Escape => {
                    if let PillState::Reviewing(p) = &state {
                        self.emit(OverlayEvent::CancelClicked(p.review_id))?;
                    }
                }
                _ => {}
            }
        }
        // A redraw can displace another Stop after this batch has drained.
        for prior in &mut self.prior_stops {
            prior.drained = true;
        }
        self.prior_stops.retain(|p| !p.drained || now < p.expires);
        if redraw {
            return self.present(self.scene.clone().unwrap(), false);
        }
        if self.hidden != 0 {
            self.deferred |= repaint;
            return Ok(());
        }
        self.refresh(now, state, countdown, repaint)
    }

    fn refresh(
        &mut self,
        now: Instant,
        state: PillState,
        countdown: Option<String>,
        mut repaint: bool,
    ) -> ResultOf<()> {
        let active = matches!(state, PillState::Running | PillState::Listening);
        let tick = self.live
            && !self.retired
            && now >= self.next_frame
            && (active || self.animation.active());
        if tick {
            self.next_frame = now + FRAME;
            repaint |= self.accept_pending(self.context.generation_id);
        }
        if repaint || tick || self.deferred || (self.pending_remap && self.animation.active()) {
            self.paint(now, repaint || self.deferred, self.deferred, tick && active)?;
            self.deferred = false;
            self.countdown = countdown;
        }
        if self.pending_remap
            && let Err(error) = self.remap()
        {
            // A transient map failure must not terminate the polling worker.
            tracing::debug!(%error, "HUD remap still pending");
        }
        if let Err(error) = self.acknowledge_layout() {
            tracing::debug!(%error, "HUD presentation acknowledgement still pending");
        }
        Ok(())
    }
}
