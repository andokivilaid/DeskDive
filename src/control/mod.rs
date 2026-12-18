//! The control owner serializes model, HUD and MCP requests for one session.

use std::{sync::Arc, time::Duration};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::{
    sync::{broadcast, mpsc, oneshot},
    time::Instant,
};

mod canvas;
mod gate;
mod instant;
mod motion;
mod native;
mod owner;
mod work;

use crate::audio::{AudioBackend, AudioError};
use crate::desktop::{
    CaptureRequest, DesktopBackend, DesktopError, MouseButton, NormPoint, Observation, Receipt,
    Rect,
};
use crate::models::{ModelBundle, ModelError, Target, Verdict};
use crate::overlay::{Overlay, OverlayError, OverlayShape};

/// Keep the original generation and scene revision across asynchronous work.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Envelope {
    pub session_id: String,
    pub generation_id: u64,
    pub seq: u64,
    pub command_id: String,
    pub observation_id: Option<u64>,
    pub scene_revision: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Action,
    SceneDelta,
    SemanticAction,
}

pub type Fragment = String;
pub type Reason = String;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Update {
    Begin(Kind),
    Delta(Fragment),
    Ready(Action),
    Cancelled(Reason),
    SceneDelta {
        base_revision: u64,
        changes: Vec<OverlayShape>,
    },
    SemanticAction {
        intent: String,
        target: String,
        expected_effect: String,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Action {
    Move {
        target: Target,
    },
    Click {
        target: Target,
        button: MouseButton,
        count: u8,
    },
    Drag {
        from: Target,
        to: Target,
    },
    Scroll {
        target: Target,
        delta: i32,
    },
    Key {
        chord: Vec<String>,
    },
    Text(String),
    Inspect {
        target: Option<Target>,
    },
    Wait(Duration),
    Stop,
    Circle {
        center: NormPoint,
        radius_px: f64,
    },
    Box {
        bounds: Rect,
    },
    Arrow {
        from: NormPoint,
        to: NormPoint,
    },
    Label {
        at: NormPoint,
        text: String,
    },
    Clear,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Gate {
    Allow,
    /// Expiry cancels the pending action. Only the matching HUD review can confirm.
    Review {
        deadline: Instant,
        review_id: u64,
    },
    Block(Reason),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResultMsg {
    Executed {
        receipt: Receipt,
        timings: Timings,
    },
    Verified(Evidence),
    Failed(Reason),
    Nack {
        reason: Reason,
        current_generation: u64,
        current_revision: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timings {
    pub queued: Duration,
    pub grounding: Option<Duration>,
    pub execution: Duration,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Evidence {
    pub observation_id: u64,
    pub verdict: Verdict,
    pub elapsed: Duration,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionState {
    Ready,
    Listening,
    Running,
    Paused,
    Editing,
    Reviewing,
    Terminated,
}

/// Read-only output for a local session. Transports choose how to display it.
#[derive(Clone, Debug)]
pub enum SessionEvent {
    State(SessionState),
    Text(String),
    Error(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlStatus {
    pub state: SessionState,
    pub session_id: String,
    pub generation_id: u64,
    pub scene_revision: u64,
    pub observation_id: Option<u64>,
    pub next_seq: u64,
    pub review_id: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct ControlConfig {
    pub deadband_px: f64,
    pub double_escape_window: Duration,
    pub review_timeout: Duration,
    pub model_timeout: Duration,
    pub capture: CaptureRequest,
}

impl Default for ControlConfig {
    fn default() -> Self {
        Self {
            deadband_px: 6.,
            double_escape_window: Duration::from_millis(400),
            review_timeout: Duration::from_secs(10),
            model_timeout: Duration::from_secs(60),
            capture: CaptureRequest::default(),
        }
    }
}

#[derive(Debug, Error)]
pub enum ControlError {
    #[error("Control session is unavailable")]
    Unavailable,
    #[error("Action blocked by session state")]
    Blocked(SessionState),
    #[error("Invalid control request: {0}")]
    InvalidRequest(String),
    #[error(transparent)]
    Desktop(#[from] DesktopError),
    #[error(transparent)]
    Overlay(#[from] OverlayError),
    #[error(transparent)]
    Audio(#[from] AudioError),
    #[error(transparent)]
    Model(#[from] ModelError),
}

pub(crate) fn blocked(state: SessionState) -> bool {
    matches!(
        state,
        SessionState::Paused
            | SessionState::Terminated
            | SessionState::Editing
            | SessionState::Reviewing
    )
}

type Reply<T> = oneshot::Sender<Result<T, ControlError>>;

// Session controls stay available while a serialized desktop operation is pending.
enum Control {
    Status(Reply<ControlStatus>),
    Subscribe(Reply<broadcast::Receiver<SessionEvent>>),
    Command(String, Reply<()>),
    Stop(Reply<()>),
    Interrupt(Envelope, Update, Reply<ResultMsg>),
    Confirm(u64, Reply<ResultMsg>),
    Cancel(u64, Reply<()>),
    BeginEdit(Reply<()>),
    Resume(Reply<()>),
    Reset(Reply<()>),
}

enum Request {
    Observe(CaptureRequest, Reply<Observation>),
    Submit(Instant, Envelope, Update, Reply<ResultMsg>),
}

/// Clones address the same owner. Only start_control creates a session.
#[derive(Clone, Debug)]
pub struct ControlHandle {
    controls: mpsc::Sender<Control>,
    requests: mpsc::Sender<Request>,
}

pub async fn start_control(
    config: ControlConfig,
    desktop: Arc<dyn DesktopBackend>,
    overlay: Arc<dyn Overlay>,
    audio: Option<Arc<dyn AudioBackend>>,
    models: ModelBundle,
) -> Result<ControlHandle, ControlError> {
    if !config.deadband_px.is_finite() || config.deadband_px < 0. {
        return Err(ControlError::InvalidRequest(
            "Invalid pointer deadband".into(),
        ));
    }
    let (controls, control_rx) = mpsc::channel(32);
    let (requests, request_rx) = mpsc::channel(32);
    // Subscribe synchronously so a broadcast backend cannot lose a stop
    // between handle delivery and the first poll of the owner task.
    let inputs = desktop.events();
    let hud = overlay.events();
    let mut owner = owner::Owner::new(config, desktop, overlay, audio, models);
    owner.listen();
    owner.present().await?;
    tokio::spawn(owner.run(control_rx, request_rx, inputs, hud));
    Ok(ControlHandle { controls, requests })
}

async fn ask<T, M>(
    sender: &mpsc::Sender<M>,
    message: impl FnOnce(Reply<T>) -> M,
) -> Result<T, ControlError> {
    let (tx, rx) = oneshot::channel();
    sender
        .send(message(tx))
        .await
        .map_err(|_| ControlError::Unavailable)?;
    rx.await.map_err(|_| ControlError::Unavailable)?
}

impl ControlHandle {
    pub async fn events(&self) -> Result<broadcast::Receiver<SessionEvent>, ControlError> {
        ask(&self.controls, Control::Subscribe).await
    }

    pub async fn status(&self) -> Result<ControlStatus, ControlError> {
        ask(&self.controls, Control::Status).await
    }

    pub async fn observe(&self, request: CaptureRequest) -> Result<Observation, ControlError> {
        ask(&self.requests, |tx| Request::Observe(request, tx)).await
    }

    pub async fn command(&self, text: String) -> Result<(), ControlError> {
        ask(&self.controls, |tx| Control::Command(text, tx)).await
    }

    /// A proposal requiring review returns a Nack without applying it. Only a
    /// matching local confirmation can resume that specific proposal.
    pub async fn submit(
        &self,
        envelope: Envelope,
        update: Update,
    ) -> Result<ResultMsg, ControlError> {
        if matches!(update, Update::Ready(Action::Stop) | Update::Cancelled(_)) {
            return ask(&self.controls, |tx| {
                Control::Interrupt(envelope, update, tx)
            })
            .await;
        }
        let queued_at = Instant::now();
        ask(&self.requests, |tx| {
            Request::Submit(queued_at, envelope, update, tx)
        })
        .await
    }

    pub async fn confirm_review(&self, review_id: u64) -> Result<ResultMsg, ControlError> {
        ask(&self.controls, |tx| Control::Confirm(review_id, tx)).await
    }

    pub async fn cancel_review(&self, review_id: u64) -> Result<(), ControlError> {
        ask(&self.controls, |tx| Control::Cancel(review_id, tx)).await
    }

    pub async fn begin_edit(&self) -> Result<(), ControlError> {
        ask(&self.controls, Control::BeginEdit).await
    }

    pub async fn resume(&self) -> Result<(), ControlError> {
        ask(&self.controls, Control::Resume).await
    }

    pub async fn reset(&self) -> Result<(), ControlError> {
        ask(&self.controls, Control::Reset).await
    }

    pub async fn stop(&self) -> Result<(), ControlError> {
        ask(&self.controls, Control::Stop).await
    }
}
