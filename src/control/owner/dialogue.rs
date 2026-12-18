//! A Brain stream stays open across tool calls. Both the initiating Brain and
//! a local confirmer can receive the final outcome of a reviewed action.
use futures::{FutureExt, stream};

use super::*;

const DEFERRED_LIMIT: usize = 256;
const MAX_QUEUED_UPDATES: usize = 8;
const MAX_TOTAL_QUEUED: usize = 32;
const MAX_PENDING_FEEDBACK: usize = 64;
const MAX_PENDING_AUDIO: usize = 64;

#[derive(Default)]
pub(super) struct Destination {
    pub caller: Option<Reply<ResultMsg>>,
    pub command_id: Option<String>,
    pub command_reply: Option<Reply<()>>,
    pub queued: Duration,
}

impl From<Reply<ResultMsg>> for Destination {
    fn from(caller: Reply<ResultMsg>) -> Self {
        Self {
            caller: Some(caller),
            ..Self::default()
        }
    }
}

pub(super) enum BrainStep {
    Event(BrainEvent),
    // Reserve the rejected call's place in the ordered response stream.
    Reject(Envelope),
}

impl BrainStep {
    fn envelope(&self) -> Option<&Envelope> {
        match self {
            Self::Event(BrainEvent::Update { envelope, .. }) | Self::Reject(envelope) => {
                Some(envelope)
            }
            _ => None,
        }
    }
}

const VOICE_ACTIVITY_RMS: f64 = 120.0;
const REFRESH_OBSERVATION_TTL: Duration = Duration::from_secs(1);

fn has_voice_energy(pcm: &[i16]) -> bool {
    if pcm.is_empty() {
        return false;
    }
    let energy: u64 = pcm
        .iter()
        .map(|&s| {
            let x = i64::from(s);
            (x * x) as u64
        })
        .sum();
    let rms = (energy as f64 / pcm.len() as f64).sqrt();
    rms >= VOICE_ACTIVITY_RMS
}

pub(super) struct Dialogue {
    events: stream::Peekable<stream::Fuse<Output<BrainEvent>>>,
    deferred: VecDeque<BrainStep>,
    pending_feedback: VecDeque<BrainInput>,
    pending_audio: VecDeque<Vec<i16>>,
    finishing: bool,
    pub(super) idle_listening: bool,
    eof: bool,
    opening_generation: u64,
    pub deadline: Instant,
    pub input: mpsc::Sender<BrainInput>,
    _cancel: tokio_util::sync::DropGuard,
}

impl Dialogue {
    fn bind_turn(&self, envelope: &mut Envelope, status: &ControlStatus) {
        // The stream keeps its opening Ctx across interruptions. Rebind only
        // that stream's updates, retaining any explicit frame/scene checks.
        if envelope.generation_id == self.opening_generation
            && self.opening_generation != status.generation_id
        {
            envelope.generation_id = status.generation_id;
            if envelope.observation_id.is_none() && envelope.scene_revision == 0 {
                envelope.scene_revision = status.scene_revision;
            }
        }
    }

    fn defer(&mut self, event: BrainEvent) -> Result<(), String> {
        if self.deferred.len() == DEFERRED_LIMIT {
            // Stopping reads here could hide a withdrawal behind a full queue.
            return Err(ModelError::Protocol(
                "Too many queued events while waiting for the desktop".into(),
            )
            .to_string());
        }
        if let BrainEvent::Update { envelope, update } = &event {
            let waiting = self
                .deferred
                .iter()
                .filter(|entry| entry.envelope().is_some());
            if waiting.clone().count() >= MAX_TOTAL_QUEUED {
                return Err("Too many queued updates".into());
            }
            if waiting
                .filter(|entry| matches!(entry, BrainStep::Event(_)))
                .count()
                >= MAX_QUEUED_UPDATES
            {
                if !matches!(update, Update::Begin(_) | Update::Delta(_)) {
                    self.deferred.push_back(BrainStep::Reject(envelope.clone()));
                }
                return Ok(());
            }
        }
        self.deferred.push_back(BrainStep::Event(event));
        Ok(())
    }

    fn prune(&mut self, envelope: &Envelope, live: bool) -> bool {
        let before = self.deferred.len();
        self.deferred.retain(|entry| {
            !entry.envelope().is_some_and(|queued| {
                queued.command_id == envelope.command_id
                    && (live
                        || (queued.session_id == envelope.session_id
                            && queued.generation_id == envelope.generation_id
                            && queued.scene_revision == envelope.scene_revision
                            && (queued.observation_id.is_none()
                                || envelope.observation_id.is_none()
                                || queued.observation_id == envelope.observation_id)))
            })
        });
        self.deferred.len() < before
    }

    pub async fn next_event(
        &mut self,
        has_job: bool,
        reviewing: bool,
        busy: bool,
    ) -> Result<BrainStep, String> {
        loop {
            let has_deferred_audio = self
                .deferred
                .iter()
                .any(|step| matches!(step, BrainStep::Event(BrainEvent::Audio(_))));
            let can_drain = !reviewing
                && ((!has_job && !self.deferred.is_empty())
                    || matches!(
                        self.deferred.front(),
                        Some(BrainStep::Event(BrainEvent::Audio(_)))
                    ));
            // Give a self-waking transport another poll before dispatching a
            // queued action. A withdrawal may be waiting behind a cooperative yield.
            let incoming = tokio::select! {
                biased;
                event = self.events.next(), if !self.eof => event,
                _ = tokio::task::yield_now(), if can_drain => {
                    if !tokio::task::coop::has_budget_remaining() {
                        continue;
                    }
                    return Ok(self.deferred.pop_front().unwrap());
                }
                else => return std::future::pending().await,
            };
            let Some(event) = incoming else {
                self.eof = true;
                self.pending_audio.clear();
                return Ok(BrainStep::Event(BrainEvent::Finished));
            };
            let event = event.map_err(|error| error.to_string())?;
            match &event {
                BrainEvent::Interrupted => {}
                BrainEvent::Update {
                    envelope,
                    update: Update::Cancelled(reason),
                } => {
                    // A withdrawal for a queued call must not reach barge_in:
                    // the active job, playback, review and siblings are unrelated.
                    if self.prune(envelope, reason == Update::LIVE_TOOL_CANCELLED) {
                        // Finished can precede the last job's result. Once that job
                        // drains, this withdrawal can be the last event of the turn.
                        if !busy && self.finishing && self.idle() {
                            return Ok(BrainStep::Event(BrainEvent::Finished));
                        }
                        continue;
                    }
                }
                BrainEvent::Finished => {}
                _ => {
                    self.finishing = false;
                    let defer = match event {
                        BrainEvent::Update {
                            update: Update::Ready(Action::Stop),
                            ..
                        } => reviewing,
                        BrainEvent::Update { .. } | BrainEvent::TextDelta(_) => {
                            busy || !self.deferred.is_empty()
                        }
                        BrainEvent::Audio(_) => reviewing || has_deferred_audio,
                        BrainEvent::Finished | BrainEvent::Interrupted => false,
                    };
                    if defer {
                        self.defer(event)?;
                        continue;
                    }
                }
            }
            return Ok(BrainStep::Event(event));
        }
    }

    pub fn backlogged(&self) -> Option<mpsc::Sender<BrainInput>> {
        (!self.pending_feedback.is_empty() || !self.pending_audio.is_empty())
            .then(|| self.input.clone())
    }

    pub fn flush_input(&mut self) {
        while let Ok(slot) = self.input.try_reserve() {
            let Some(item) = self
                .pending_feedback
                .pop_front()
                .or_else(|| self.pending_audio.pop_front().map(BrainInput::Audio))
            else {
                break;
            };
            slot.send(item);
        }
        if self.input.is_closed() {
            self.pending_feedback.clear();
            self.pending_audio.clear();
        }
    }

    fn send_audio(&mut self, pcm: Vec<i16>) {
        if self.pending_audio.len() == MAX_PENDING_AUDIO {
            self.pending_audio.pop_front();
        }
        self.pending_audio.push_back(pcm);
        self.flush_input();
    }

    fn idle(&self) -> bool {
        self.deferred.is_empty() && self.pending_feedback.is_empty()
    }

    // Idle speech has priority. If the previous stream is already finished,
    // apply the onset gate to this PCM instead of sending it to a retiring turn.
    fn finished_now(&mut self) -> bool {
        self.idle()
            && (self.finishing
                || matches!(
                    std::pin::Pin::new(&mut self.events).peek().now_or_never(),
                    Some(None | Some(Ok(BrainEvent::Finished)))
                ))
    }
}

/// A barge-in cancels the reply, but the recognizer still owns the new utterance.
pub(super) struct Microphone {
    pub events: Output<SpeechEvent>,
    onset: SpeechOnset,
    _cancel: tokio_util::sync::DropGuard,
}

impl Owner {
    pub(super) async fn command(&mut self, text: String, reply: Option<Reply<()>>) {
        let instant = self
            .desktop
            .capabilities()
            .capture
            .then(|| instant::parse(&text))
            .flatten();
        let error = if matches!(self.status.state, Terminated | Paused | Reviewing) {
            Some(ControlError::Blocked(self.status.state))
        } else if text.trim().is_empty() {
            Some(ControlError::InvalidRequest("Empty command".into()))
        } else {
            instant.as_ref().and_then(|update| self.input_error(update))
        };
        if let Some(error) = error {
            if let Some(reply) = reply {
                let _ = reply.send(Err(error));
            }
            return;
        }
        let mut mic = self.speech.take();
        if let Some(microphone) = &mut mic {
            microphone.onset = SpeechOnset::default();
        }
        if let Err(error) = self.interrupt(Running).await {
            if let Some(reply) = reply {
                let _ = reply.send(Err(error));
            }
            return;
        }
        self.speech = mic;
        if self.speech.is_none() {
            self.listen();
        }
        let Some(update) = instant else {
            self.prepare_brain(BrainInput::Text(text), reply);
            return;
        };
        self.hud_command = Some(Arc::from(text));
        self.submit_instant(update, reply).await;
    }

    pub(super) async fn submit_instant(&mut self, update: Update, reply: Option<Reply<()>>) {
        self.instant_turn = true;
        self.submit(
            Envelope {
                session_id: self.status.session_id.clone(),
                generation_id: self.status.generation_id,
                seq: self.status.next_seq,
                command_id: format!("instant-{}", self.status.next_seq),
                observation_id: self.status.observation_id,
                scene_revision: self.status.scene_revision,
            },
            update,
            Destination {
                command_reply: reply,
                ..Destination::default()
            },
        )
        .await;
    }

    pub(super) fn prepare_brain(&mut self, input: BrainInput, reply: Option<Reply<()>>) {
        self.preparing_voice = matches!(input, BrainInput::Audio(_));
        self.preparing_audio.clear();
        self.hud_command = match &input {
            BrainInput::Text(text) => Some(Arc::from(text.as_str())),
            _ => None,
        };
        let mut work = self.work();
        let request = self.config.capture.clone();
        let scene = self.scene();
        let context = self.hud_context();
        let cues = self.feedback();
        self.active_command = None;
        self.job = Some(Box::pin(async move {
            let result = async {
                work.wait(work.overlay.present_hud(scene, context)).await?;
                cues.send(HudCueKind::Phase(HudPhase::Thinking));
                if work.desktop.capabilities().capture {
                    work.capture(request).await?;
                }
                Ok(input)
            }
            .await;
            (work, Completion::Prompt(reply, result))
        }));
    }

    fn stream_context(&self) -> Ctx {
        let mut ctx = self.context(CancellationToken::new());
        if self.models.capabilities.brain_audio_input {
            // The transport takes a fixed Instant. For duplex streams only the
            // owner can enforce the renewable turn deadline, so park that timer
            // beyond the session lifetime. Dropping either stream cancels it.
            ctx.deadline = Instant::now() + Duration::from_secs(u32::MAX.into());
        }
        ctx
    }

    pub(super) fn open_idle_brain(&mut self) {
        let (input, mut rx) = mpsc::channel(128);
        let ctx = self.stream_context();
        let cancel = ctx.cancellation_token.clone().drop_guard();
        let events = self
            .models
            .brain
            .open(ctx, stream::poll_fn(move |cx| rx.poll_recv(cx)).boxed());
        self.dialogue = Some(Dialogue {
            input,
            events: events.fuse().peekable(),
            pending_feedback: VecDeque::new(),
            pending_audio: VecDeque::new(),
            finishing: false,
            idle_listening: true,
            eof: false,
            deferred: VecDeque::new(),
            opening_generation: self.status.generation_id,
            _cancel: cancel,
            deadline: Instant::now() + Duration::from_secs(u32::MAX.into()),
        });
    }

    pub(super) fn open_brain(&mut self, prompt: BrainInput) {
        let (input, mut rx) = mpsc::channel(128);
        let _ = input.try_send(prompt);
        if let Some(observation) = self.last.clone() {
            let _ = input.try_send(BrainInput::Observation {
                observation,
                scene_revision: self.status.scene_revision,
            });
        }
        let mut pending_audio = std::mem::take(&mut self.preparing_audio);
        while let Ok(slot) = input.try_reserve() {
            let Some(pcm) = pending_audio.pop_front() else {
                break;
            };
            slot.send(BrainInput::Audio(pcm));
        }
        let ctx = self.stream_context();
        let cancel = ctx.cancellation_token.clone().drop_guard();
        let deadline = Instant::now() + self.config.model_timeout;
        let events = self
            .models
            .brain
            .open(ctx, stream::poll_fn(move |cx| rx.poll_recv(cx)).boxed());
        self.dialogue = Some(Dialogue {
            input,
            events: events.fuse().peekable(),
            pending_feedback: VecDeque::new(),
            pending_audio,
            finishing: false,
            idle_listening: false,
            eof: false,
            deferred: VecDeque::new(),
            opening_generation: self.status.generation_id,
            _cancel: cancel,
            deadline,
        });
    }

    async fn stop_playback(&mut self) {
        self.audio_queue.clear();
        self.playback = None;
        if let Some(audio) = &self.audio
            && let Err(error) = audio.flush_playback().await
        {
            self.report_error(error);
        }
    }

    async fn barge_in(&mut self) {
        if let Some(pending) = &mut self.pending {
            pending.withdraw(None);
            if let Some(brain) = &mut self.dialogue {
                brain.deferred.clear();
            }
            self.stop_playback().await;
            return;
        }
        if self.models.capabilities.brain_audio_input
            && let Some(mut brain) = self.dialogue.take()
        {
            // The opening PCM is already on this socket. Detach it during
            // cleanup so a drained job cannot reply to a withdrawn tool.
            let microphone = self.speech.take();
            brain.deferred.clear();
            brain.pending_feedback.clear();
            brain.finishing = false;
            if self.interrupt(Running).await.is_ok() {
                brain.deadline = Instant::now() + self.config.model_timeout;
                self.dialogue = Some(brain);
                self.speech = microphone;
                if let Err(error) = self.present().await {
                    self.pause_with_error(error).await;
                }
            }
            return;
        }
        self.interrupt_speech().await;
    }

    async fn interrupt_speech(&mut self) {
        // Local STT owns the start of the next utterance, even after closing
        // the previous HTTP brain.
        let microphone = self.speech.take();
        let state = if microphone.is_some() {
            Listening
        } else {
            Ready
        };
        if self.interrupt(state).await.is_ok() {
            self.speech = microphone;
        }
    }

    pub(super) fn respond(
        &mut self,
        reply: Destination,
        mut result: Result<ResultMsg, ControlError>,
    ) {
        if let Ok(ResultMsg::Executed { timings, .. }) = &mut result {
            timings.queued = reply.queued;
        }
        if let (Some(command_id), Some(brain)) = (reply.command_id, &mut self.dialogue)
            && !brain.eof
            && !brain.input.is_closed()
        {
            let result = match &result {
                Ok(msg) => msg.clone(),
                Err(error) => ResultMsg::Failed(error.to_string()),
            };
            brain
                .pending_feedback
                .push_back(BrainInput::ToolResult { command_id, result });
            if let Some(observation) = self.last.clone() {
                brain.pending_feedback.push_back(BrainInput::Observation {
                    observation,
                    scene_revision: self.status.scene_revision,
                });
            }
            brain.flush_input();
        }
        if let Some(caller) = reply.caller {
            let _ = caller.send(result);
        } else if reply.command_reply.is_some() || (self.instant_turn && self.pending.is_none()) {
            let outcome = result.and_then(|msg| match msg {
                ResultMsg::Failed(reason) => Err(ControlError::InvalidRequest(reason)),
                ResultMsg::Nack { reason, .. } if self.pending.is_none() => {
                    Err(ControlError::InvalidRequest(reason))
                }
                _ => Ok(()),
            });
            if let Some(caller) = reply.command_reply {
                let _ = caller.send(outcome);
            } else if let Err(error) = outcome {
                self.report_error(error);
            }
        }
    }

    async fn brain_error(&mut self, error: impl std::fmt::Display) {
        if let Some(pending) = &mut self.pending {
            pending.withdraw(None);
            self.dialogue = None;
            self.stop_playback().await;
            self.report_error(error);
        } else {
            self.pause_with_error(error).await;
        }
    }

    pub(super) fn push_live_observation(&mut self, observation: Observation) {
        self.status.observation_id = Some(observation.observation_id);
        self.last = Some(observation.clone());
        if let Some(brain) = &mut self.dialogue
            && !brain.eof
            && !brain.input.is_closed()
        {
            brain.pending_feedback.push_back(BrainInput::Observation {
                observation,
                scene_revision: self.status.scene_revision,
            });
            brain.flush_input();
        }
    }

    fn maybe_refresh_capture(&mut self) {
        if !self.desktop.capabilities().capture || self.refresh_capture.is_some() {
            return;
        }
        if self
            .last
            .as_ref()
            .is_some_and(|obs| obs.captured_at.elapsed() < REFRESH_OBSERVATION_TTL)
        {
            return;
        }
        let desktop = self.desktop.clone();
        let request = self.capture_request.clone();
        self.refresh_capture = Some(Box::pin(async move { desktop.observe(request).await }));
    }

    pub(super) async fn brain_event(&mut self, step: Result<BrainStep, String>) {
        let event = match step {
            Ok(BrainStep::Event(event)) => event,
            Ok(BrainStep::Reject(envelope)) => {
                self.respond(
                    Destination {
                        command_id: Some(envelope.command_id),
                        ..Destination::default()
                    },
                    Ok(self.nack("Too many queued updates")),
                );
                return;
            }
            Err(error) => {
                self.brain_error(error).await;
                return;
            }
        };
        if self
            .dialogue
            .as_ref()
            .is_some_and(|brain| brain.idle_listening)
        {
            match &event {
                BrainEvent::Finished => {
                    if self.dialogue.as_ref().is_some_and(|brain| brain.eof) {
                        self.dialogue = None;
                    }
                    return;
                }
                BrainEvent::Interrupted => return,
                BrainEvent::Audio(_) | BrainEvent::TextDelta(_) | BrainEvent::Update { .. } => {
                    if let Some(brain) = &mut self.dialogue {
                        brain.idle_listening = false;
                        brain.deadline = Instant::now() + self.config.model_timeout;
                    }
                    self.status.state = Running;
                    if !matches!(event, BrainEvent::Update { .. }) {
                        let _ = self.present().await;
                    }
                }
            }
        }
        match event {
            BrainEvent::Update {
                mut envelope,
                update,
            } => {
                if let Some(brain) = &self.dialogue {
                    brain.bind_turn(&mut envelope, &self.status);
                }
                if let Update::Cancelled(reason) = &update {
                    if let Some(pending) = &mut self.pending {
                        pending.withdraw(Some(&envelope.command_id));
                        return;
                    }
                    if reason == Update::LIVE_TOOL_CANCELLED
                        && self.models.capabilities.brain_audio_input
                    {
                        self.status.next_seq += 1;
                        if self.job.is_none()
                            || self.active_command.as_ref() == Some(&envelope.command_id)
                        {
                            self.barge_in().await;
                        }
                        return;
                    }
                }
                let command_id = (!matches!(
                    update,
                    Update::Begin(_) | Update::Delta(_) | Update::Cancelled(_)
                ))
                .then(|| envelope.command_id.clone());
                self.submit(
                    envelope,
                    update,
                    Destination {
                        command_id,
                        ..Destination::default()
                    },
                )
                .await;
            }
            BrainEvent::Audio(pcm) => {
                if self.audio.is_none() {
                    return;
                }
                let queued_samples: usize = self.audio_queue.iter().map(Vec::len).sum();
                if self.audio_queue.len() >= MAX_AUDIO_CHUNKS
                    || queued_samples.saturating_add(pcm.len()) > MAX_AUDIO_SAMPLES
                {
                    self.brain_error("Too many queued audio chunks").await;
                    return;
                }
                self.audio_queue.push_back(pcm);
                if self.playback.is_none() {
                    self.start_playback();
                }
            }
            BrainEvent::Finished => self.dialogue.as_mut().unwrap().finishing = true,
            BrainEvent::Interrupted => self.barge_in().await,
            BrainEvent::TextDelta(text) => {
                let _ = self.events.send(SessionEvent::Text(text));
            }
        }
    }

    pub(super) fn start_playback(&mut self) {
        if let (Some(pcm), Some(audio)) = (self.audio_queue.pop_front(), self.audio.clone()) {
            self.playback = Some(Box::pin(async move { audio.play_24k(pcm).await }));
        }
    }

    pub(super) fn draining_audio(&self) -> bool {
        self.dialogue
            .as_ref()
            .is_some_and(|brain| brain.finishing && brain.idle())
            && self.job.is_none()
            && self.pending.is_none()
            && self.playback.is_none()
            && self.speech.is_some()
            && self.audio.as_ref().is_some_and(|audio| audio.is_playing())
    }

    pub(super) async fn finish_if_idle(&mut self) -> bool {
        if let Some(brain) = &self.dialogue {
            if brain.idle_listening {
                return false;
            }
            if brain.pending_feedback.len() > MAX_PENDING_FEEDBACK {
                self.brain_error("Too many pending responses").await;
                return false;
            }
            if !brain.finishing || !brain.idle() {
                return false;
            }
        } else if !self.instant_turn {
            return false;
        }
        if self.job.is_some() || self.pending.is_some() || self.playback.is_some() {
            return false;
        }
        if self.draining_audio() {
            return true;
        }
        let keep_live = self.models.capabilities.persistent_dialogue
            && self.models.capabilities.brain_audio_input
            && self.speech.is_some()
            && self
                .dialogue
                .as_ref()
                .is_some_and(|brain| !brain.eof && !brain.input.is_closed());
        if keep_live {
            // Keep the live duplex WebSocket open across turns so follow-up speech
            // streams straight to server VAD with zero reconnect or onset delay.
            self.partial(String::new());
            self.repeats.reset();
            self.active_command = None;
            self.hud_command = None;
            self.review_observation = None;
            self.status.generation_id += 1;
            if let Some(brain) = &mut self.dialogue {
                brain.finishing = false;
                brain.idle_listening = true;
                brain.deadline = Instant::now() + Duration::from_secs(u32::MAX.into());
            }
        } else if self.dialogue.is_some() {
            // The recognizer owns the next utterance, even as the old turn ends.
            let microphone = self.speech.take();
            self.retire_generation();
            self.speech = microphone;
        } else if self.instant_turn {
            self.status.generation_id += 1;
            self.repeats.reset();
            self.hud_command = None;
        }
        self.instant_turn = false;
        if self.speech.is_some() {
            self.status.state = Listening;
        } else {
            self.status.state = Ready;
            self.listen();
        }
        let _ = self
            .overlay
            .finish_hud(self.scene(), self.hud_context())
            .await;
        false
    }
}

impl Owner {
    pub(in crate::control) fn listen(&mut self) {
        let Some(audio) = self.audio.clone() else {
            return;
        };
        if !self.models.capabilities.speech_input {
            return;
        }
        let duplex = self.models.capabilities.brain_audio_input;
        let events = self.events.clone();
        let pcm = audio
            .capture_16k()
            .inspect(move |chunk| {
                if let Err(error) = chunk {
                    tracing::warn!("Microphone stopped. {error}");
                    let _ = events.send(SessionEvent::Error(error.to_string()));
                }
            })
            .take_while(|chunk| futures::future::ready(chunk.is_ok()))
            .filter_map(move |chunk| {
                // A duplex adapter distinguishes speaker echo from near-end speech.
                futures::future::ready(chunk.ok().filter(|_| duplex || !audio.is_playing()))
            })
            .boxed();
        let ctx = self.context(CancellationToken::new());
        self.speech = Some(Microphone {
            _cancel: ctx.cancellation_token.clone().drop_guard(),
            onset: SpeechOnset::default(),
            events: self.models.speech.open(ctx, pcm),
        });
        if self.status.state == Ready {
            self.status.state = Listening;
        }
        if duplex {
            if self.models.capabilities.persistent_dialogue && self.dialogue.is_none() {
                // Connect immediately so Turn 1 streams straight to Gemini server
                // VAD with zero local 300 ms SpeechOnset gate.
                self.open_idle_brain();
            } else {
                self.models.brain.warm(&self.status.session_id);
            }
        }
    }

    pub(super) fn partial(&mut self, text: String) {
        if self.status.state != Listening || (text.is_empty() && !self.has_partial) {
            return;
        }
        self.has_partial = !text.is_empty();
        self.feedback().send(HudCueKind::Partial(text));
    }

    pub(super) async fn speech_event(&mut self, event: Option<Result<SpeechEvent, ModelError>>) {
        let prompt = match event {
            Some(Ok(SpeechEvent::Partial(text))) => {
                self.partial(text);
                return;
            }
            Some(Ok(SpeechEvent::Final(text))) => {
                self.partial(String::new());
                if text.trim().is_empty() {
                    return;
                }
                if self.status.state == Running
                    || self.dialogue.is_some()
                    || (self.desktop.capabilities().capture && instant::parse(&text).is_some())
                {
                    self.command(text, None).await;
                    return;
                }
                BrainInput::Text(text)
            }
            Some(Ok(SpeechEvent::Audio(pcm))) if self.models.capabilities.brain_audio_input => {
                let audio_playing = self.audio.as_ref().is_some_and(|audio| audio.is_playing());
                if self.job.is_none()
                    && self.playback.is_none()
                    && !audio_playing
                    && let Some(brain) = &mut self.dialogue
                    && !brain.idle_listening
                    && brain.finished_now()
                {
                    brain.finishing = true;
                    let _ = self.finish_if_idle().await;
                }
                if self.dialogue.as_ref().is_some_and(|brain| !brain.eof) {
                    let idle_speech = self
                        .dialogue
                        .as_ref()
                        .is_some_and(|brain| brain.idle_listening)
                        && has_voice_energy(&pcm);
                    if let Some(brain) = &mut self.dialogue {
                        brain.send_audio(pcm);
                    }
                    if idle_speech {
                        self.maybe_refresh_capture();
                    }
                    return;
                }
                if self.preparing_voice {
                    if self.preparing_audio.len() == MAX_PENDING_AUDIO {
                        self.preparing_audio.pop_front();
                    }
                    self.preparing_audio.push_back(pcm);
                    return;
                }
                let gate = &mut self.speech.as_mut().unwrap().onset;
                if audio_playing {
                    *gate = SpeechOnset::default();
                    return;
                }
                let Some(onset) = gate.push(pcm) else {
                    return;
                };
                self.partial(String::new());
                if self.dialogue.is_some() {
                    let microphone = self.speech.take();
                    if self.interrupt(Running).await.is_err() {
                        return;
                    }
                    self.speech = microphone;
                }
                BrainInput::Audio(onset)
            }
            Some(Ok(SpeechEvent::SpeechStarted)) => {
                self.partial(String::new());
                if self.status.state == Running {
                    self.interrupt_speech().await;
                }
                return;
            }
            Some(Err(ModelError::DeadlineExceeded)) => {
                self.partial(String::new());
                self.speech = None;
                self.listen();
                return;
            }
            None | Some(Err(_)) => {
                self.partial(String::new());
                if let Some(Err(error)) = event {
                    tracing::warn!("Voice input stopped. {error}");
                }
                self.speech = None;
                if self.status.state == Listening {
                    self.status.state = Ready;
                    let _ = self.present().await;
                }
                return;
            }
            _ => return,
        };
        self.status.state = Running;
        self.prepare_brain(prompt, None);
    }
}

/// Measure 10 ms windows across capture packets. Keep 300 ms of pre-roll and
/// the entire candidate, including brief dips between voiced syllables.
struct SpeechOnset {
    recent: VecDeque<i16>,
    voiced: usize,
    active_span: usize,
    gap: usize,
    window: OnsetWindow,
    quiet: usize,
    quiet_energy: u64,
    last_voiced_rms: f64,
    floor: f64,
}

#[derive(Default)]
struct OnsetWindow {
    samples: usize,
    hits: usize,
    energy: u64,
}

impl OnsetWindow {
    fn rms(&self) -> f64 {
        (self.energy as f64 / self.samples as f64).sqrt()
    }

    fn voiced(&self, threshold: f64) -> bool {
        self.hits >= 2 && self.rms() >= threshold
    }
}

impl Default for SpeechOnset {
    fn default() -> Self {
        Self {
            recent: VecDeque::new(),
            voiced: 0,
            active_span: 0,
            gap: 0,
            window: OnsetWindow::default(),
            quiet: 0,
            quiet_energy: 0,
            last_voiced_rms: 0.,
            floor: Self::MIN_FLOOR,
        }
    }
}

impl SpeechOnset {
    const WINDOW: usize = 160;
    const ONSET: usize = 4_800;
    const PREROLL: usize = 4_800;
    const MAX_GAP: usize = 640;
    const MIN_FLOOR: f64 = 100.0;
    const MAX_FLOOR: f64 = 360.0;

    fn threshold(&self) -> f64 {
        2.8 * self.floor
    }

    fn reset_candidate(&mut self) {
        self.voiced = 0;
        self.active_span = 0;
        self.gap = 0;
        self.window = OnsetWindow::default();
        self.quiet = 0;
        self.quiet_energy = 0;
        self.last_voiced_rms = 0.;
    }

    fn background(&mut self, rms: f64) {
        if rms < self.threshold() {
            let alpha = if rms > self.floor { 0.08 } else { 0.12 };
            self.floor =
                (self.floor + alpha * (rms - self.floor)).clamp(Self::MIN_FLOOR, Self::MAX_FLOOR);
        }
        self.reset_candidate();
    }

    fn credit(&mut self, window: OnsetWindow) {
        self.voiced = (self.voiced + window.samples).min(Self::ONSET);
        self.gap = 0;
        if window.samples >= 2 {
            self.last_voiced_rms = window.rms();
        }
    }

    fn finish_window(&mut self, threshold: f64) {
        let window = std::mem::take(&mut self.window);
        if window.voiced(threshold) {
            self.credit(window);
        } else if self.voiced > 0 {
            self.gap += Self::WINDOW;
            if self.gap > Self::MAX_GAP {
                self.reset_candidate();
            }
        } else {
            self.background(window.rms());
        }
    }

    fn measure(&mut self, sample: i16) {
        let threshold = self.threshold();
        let amplitude = sample.unsigned_abs();
        let hit = f64::from(amplitude) >= threshold;
        if self.active_span == 0 && hit {
            self.window = OnsetWindow::default();
            self.active_span = 1;
        } else if self.active_span != 0 {
            self.active_span += 1;
        }
        self.window.samples += 1;
        self.window.hits += usize::from(hit);
        self.window.energy += u64::from(amplitude).pow(2);
        if self.window.samples == Self::WINDOW {
            self.finish_window(threshold);
        } else if self.voiced > 0
            && self.voiced + self.window.samples >= Self::ONSET
            && self.window.voiced(threshold)
        {
            self.voiced = Self::ONSET;
        }
    }

    fn close_tail(&mut self) {
        let window = std::mem::take(&mut self.window);
        let sustained = self.voiced > 0
            && self.gap == 0
            && window.samples == 1
            && window.hits == 1
            && window.rms() <= 4.0 * self.last_voiced_rms;
        // A single hit can continue a syllable, but cannot finish onset.
        if window.voiced(self.threshold()) || (sustained && self.voiced + 1 < Self::ONSET) {
            self.credit(window);
        } else if self.voiced == 0 {
            self.reset_candidate();
        } else {
            self.gap += window.samples;
        }
    }

    fn observe(&mut self, sample: i16) {
        // Hold a trailing valley apart until we know whether it spans 10 ms.
        let threshold = self.threshold();
        if self.active_span != 0 && f64::from(sample.unsigned_abs()) < threshold {
            self.quiet += 1;
            self.quiet_energy += u64::from(sample.unsigned_abs()).pow(2);
            if self.voiced == 0 && self.window.samples + self.quiet == Self::WINDOW {
                let combined_rms =
                    ((self.window.energy + self.quiet_energy) as f64 / Self::WINDOW as f64).sqrt();
                if self.window.hits < 2 || combined_rms < threshold {
                    self.background(combined_rms);
                    return;
                }
            }
            if self.quiet == Self::WINDOW && self.window.samples > 0 {
                self.close_tail();
            }
            if self.quiet >= Self::WINDOW && self.gap + self.quiet > Self::MAX_GAP {
                self.reset_candidate();
            }
            return;
        }
        let quiet = std::mem::take(&mut self.quiet);
        self.quiet_energy = 0;
        if self.voiced > 0 && quiet >= Self::WINDOW {
            self.gap += quiet;
            self.active_span += quiet;
        } else {
            // Short valleys belong in the RMS measurement, including those
            // split across packets. The original samples are in the pre-roll.
            for offset in (1..=quiet).rev() {
                self.measure(self.recent[self.recent.len() - 1 - offset]);
                if self.voiced == Self::ONSET {
                    return;
                }
            }
        }
        self.measure(sample);
    }

    fn push(&mut self, pcm: Vec<i16>) -> Option<Vec<i16>> {
        let mut samples = pcm.into_iter();
        while let Some(sample) = samples.next() {
            self.recent.push_back(sample);
            self.observe(sample);
            // Replaying a short valley can complete onset before the current
            // sample. Return its tail before trimming any more pre-roll.
            if self.voiced == Self::ONSET {
                self.reset_candidate();
                return Some(self.recent.drain(..).chain(samples).collect());
            }
            let keep = Self::PREROLL + self.active_span + self.quiet;
            if self.recent.len() > keep {
                self.recent.drain(..self.recent.len() - keep);
            }
        }
        None
    }
}

#[cfg(test)]
mod speech_onset {
    use super::SpeechOnset;

    #[test]
    fn repeated_utterances_and_their_dips_do_not_raise_the_floor() {
        let mut gate = SpeechOnset::default();
        assert!(gate.push(vec![140; 16_000]).is_none());
        let floor = gate.floor;
        for _ in 0..4 {
            let utterance = [vec![600; 2_400], vec![270; 640], vec![450; 2_400]].concat();
            assert!(gate.push(utterance).is_some());
            assert_eq!(gate.floor, floor);
        }
    }

    #[test]
    fn quiet_syllables_keep_short_dips_without_counting_them_as_voice() {
        let mut gate = SpeechOnset::default();
        assert!(gate.push(vec![47; 5_127]).is_none());
        let utterance = [
            vec![450; 1_600],
            vec![80; 320],
            vec![600; 1_600],
            vec![55; 640],
            vec![500; 1_599],
        ]
        .concat();
        for chunk in utterance.chunks(237) {
            assert!(gate.push(chunk.to_vec()).is_none());
        }
        let tail = vec![500, 17, 25];
        let pcm = gate.push(tail.clone()).expect("300 ms of speech");
        assert_eq!(pcm, [vec![47; 4_800], utterance, tail].concat());
    }

    #[test]
    fn a_valley_at_onset_preserves_the_full_pre_roll_and_packet_tail() {
        let mut gate = SpeechOnset::default();
        let pcm = [vec![7; 4_800], vec![600; 4_799], vec![0, 600, 19]].concat();
        let captured = gate.push(pcm.clone()).unwrap();
        assert_eq!(captured.len(), pcm.len());
        assert_eq!(captured, pcm);
    }

    #[test]
    fn a_fifth_quiet_window_breaks_the_run_and_trims_the_pre_roll() {
        let mut gate = SpeechOnset::default();
        assert!(gate.push(vec![550; 4_640]).is_none());
        assert!(gate.push(vec![20; 800]).is_none());
        assert!(gate.push(vec![450; 4_799]).is_none());
        let pcm = gate.push(vec![450]).expect("a fresh 300 ms run");
        assert_eq!(
            pcm,
            [vec![550; 4_000], vec![20; 800], vec![450; 4_800]].concat()
        );
    }

    #[test]
    fn a_mixed_window_neither_shortens_a_long_gap_nor_erases_a_quiet_syllable() {
        let mut gate = SpeechOnset::default();
        let separated = [vec![600; 4_640], vec![0; 720], vec![600; 80]].concat();
        assert!(gate.push(separated).is_none());

        let mut gate = SpeechOnset::default();
        let speech = [vec![300; 2_320], vec![0; 640], vec![300; 2_640]].concat();
        assert_eq!(gate.push(speech.clone()), Some(speech));
    }

    #[test]
    fn single_peaks_separated_by_a_pause_do_not_complete_onset() {
        for gap in [500, 640] {
            let mut gate = SpeechOnset::default();
            let pcm = [
                vec![600; 4640],
                vec![0; 80],
                vec![600],
                vec![0; gap],
                vec![i16::MIN],
                vec![0; 159],
                vec![600],
            ]
            .concat();
            assert!(gate.push(pcm).is_none(), "{gap}");
        }
    }

    #[test]
    fn loud_partial_tail_is_retained_across_a_forty_ms_pause() {
        for level in [4000, i16::MAX] {
            let mut gate = SpeechOnset::default();
            let pcm = [vec![level; 2241], vec![0; 640], vec![level; 2559]].concat();
            assert!(gate.push(pcm.clone()).as_ref() == Some(&pcm));
        }
    }

    #[test]
    fn quiet_gaps_use_sample_boundaries_even_when_a_syllable_ends_mid_window() {
        for level in [300, 4000] {
            for first in [2_240, 2_241, 2_320, 2_399] {
                for gap in [639, 640, 641, 720] {
                    let mut gate = SpeechOnset::default();
                    let needed = if gap <= 640 { 4_800 - first } else { 4_800 };
                    // With a one-sample remainder the last window needs a second hit.
                    let needed = needed + usize::from(needed % SpeechOnset::WINDOW == 1);
                    let pcm = [vec![level; first], vec![0; gap], vec![level; needed]].concat();
                    for chunk in pcm[..pcm.len() - 1].chunks(137) {
                        assert!(
                            gate.push(chunk.to_vec()).is_none(),
                            "{first} then {gap} quiet"
                        );
                    }
                    assert!(
                        gate.push(vec![level]).as_ref() == Some(&pcm),
                        "{level}: {first} then {gap} quiet"
                    );
                }
            }
        }
    }

    #[test]
    fn a_single_final_hit_cannot_trigger_on_the_following_silence() {
        let mut gate = SpeechOnset::default();
        let pcm = [vec![600; 2_399], vec![0; 640], vec![600; 2_401]].concat();
        assert!(gate.push(pcm).is_none());
        assert_eq!((gate.voiced, gate.window.hits), (4_799, 1));
        assert!(gate.push(vec![0; 160]).is_none());
    }

    #[test]
    fn opening_partial_window_preserves_the_exact_pause_length() {
        let mut gate = SpeechOnset::default();
        assert!(
            gate.push([vec![4000; 80], vec![0; 720], vec![4000; 4640]].concat())
                .is_none()
        );
        let mut gate = SpeechOnset::default();
        let pcm = [vec![4000; 80], vec![0; 640], vec![4000; 4720]].concat();
        assert!(gate.push(pcm.clone()).as_ref() == Some(&pcm));
        let mut gate = SpeechOnset::default();
        assert!(
            gate.push([vec![4000; 80], vec![0; 80], vec![4000]].concat())
                .is_none()
        );
        assert_eq!((gate.voiced, gate.window.samples), (160, 1));
    }

    #[test]
    fn short_voiced_syllable_separates_two_forty_ms_pauses() {
        let pcm = [
            vec![600; 2240],
            vec![0; 640],
            vec![600; 80],
            vec![0; 640],
            vec![600; 2480],
        ]
        .concat();
        assert!(SpeechOnset::default().push(pcm.clone()).as_ref() == Some(&pcm));
    }

    #[test]
    fn isolated_spikes_do_not_extend_the_next_utterance() {
        // Even a full-scale impulse can exceed the RMS threshold on its own.
        for peak in [1_000, i16::MIN] {
            let mut gate = SpeechOnset::default();
            assert!(gate.push(vec![peak]).is_none());
            assert!(gate.push(vec![0; 159]).is_none());
            assert_eq!((gate.voiced, gate.active_span, gate.gap), (0, 0, 0));
            assert!(gate.push(vec![600; 4_799]).is_none());
            assert!(gate.push(vec![600]).is_some());
        }
    }

    #[test]
    fn a_full_scale_impulse_cannot_complete_a_sustained_utterance() {
        let mut gate = SpeechOnset::default();
        for peak in [i16::MAX, i16::MIN] {
            for quiet in [159, 160, 320, 639, 640, 641] {
                let mut candidate = SpeechOnset::default();
                assert!(candidate.push(vec![600; 4_640]).is_none());
                assert!(candidate.push(vec![peak]).is_none());
                assert!(candidate.push(vec![0; quiet]).is_none());
                assert!(
                    candidate.push(vec![600; 159]).is_none(),
                    "{peak} then {quiet}"
                );
            }
        }
        let impulse = [vec![i16::MIN], vec![0; 159]].concat();
        assert!(gate.push(vec![600; 4_640]).is_none());
        assert!(gate.push(impulse.clone()).is_none());
        assert!(gate.push(vec![600; 159]).is_none());
        assert!(gate.push(vec![600]).is_some());

        assert!(gate.push(vec![600; 4_640]).is_none());
        assert!(gate.push(impulse.repeat(32)).is_none());
        assert!(gate.push(vec![600; 4_799]).is_none());
        assert!(gate.push(vec![600]).is_some());
    }

    #[test]
    fn a_zero_crossing_at_a_window_edge_is_still_part_of_the_waveform() {
        let mut gate = SpeechOnset::default();
        let speech: Vec<_> = (0..4_800)
            .map(|i| (600.0 * (std::f64::consts::TAU * f64::from(i) / 128.0).cos()) as i16)
            .collect();
        assert_eq!(gate.push(speech.clone()), Some(speech));
    }

    #[test]
    fn a_single_peak_during_a_dip_neither_counts_as_voice_nor_restarts_the_gap() {
        for offset in [0, 79, 159] {
            let mut gate = SpeechOnset::default();
            assert!(gate.push(vec![600; 4_640]).is_none());
            assert!(gate.push(vec![0; 320]).is_none());
            let mut impulse = vec![0; 160];
            impulse[offset] = i16::MIN;
            assert!(gate.push(impulse).is_none());
            assert!(gate.push(vec![0; 320]).is_none());
            assert!(gate.push(vec![600; 4_799]).is_none());
            assert!(gate.push(vec![600]).is_some());
        }
    }

    #[test]
    fn steady_ambient_noise_and_a_step_up_stay_quiet() {
        let mut gate = SpeechOnset::default();
        // The peaks cross the instantaneous threshold, but each full window
        // measures about 188 RMS before the step and 501 RMS afterwards.
        for peak in [420, 1_120] {
            let noise = [peak, 0, 0, 0, 0, -peak, 0, 0, 0, 0].repeat(1_600);
            assert!(gate.push(noise).is_none());
        }
        assert_eq!(gate.floor, 360.0);
        assert!(gate.push(vec![1_100; 4_800]).is_some());
    }
}
