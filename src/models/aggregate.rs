//! One gateway with `/speech`, `/brain`, `/motor` and `/verify` under the profile
//! endpoint. Each HTTP POST or WebSocket message carries
//! `{session_id, generation_id, model, input}`.
//! Responses are typed JSON events (SSE, NDJSON or one object per WS frame).
//! WS clients half-close with input.type = "end", servers send "end" or close.
//! Verify returns a single serialized Verdict. PCM arrays use signed mono i16,
//! 16 kHz up and 24 kHz down. Images are base64 JPEGs with source geometry.

use std::sync::Arc;

use futures::{FutureExt, StreamExt, TryStreamExt, future::BoxFuture, stream};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use super::{
    Brain, BrainEvent, BrainInput, Check, Ctx, Input, ModelBundle, ModelCapabilities, ModelError,
    Motor, MotorEvent, MotorGoal, MotorStatus, OsPredicate, Output, Pcm, ProfileConfig, Speech,
    SpeechEvent, Verdict, Verify,
    brain::{
        media::{jpeg, tool_result},
        tools::{valid_point, validated},
        transport::{Records, Transport, invalid_response, output, receive, send},
    },
};
use crate::{control::Envelope, desktop::Observation};

#[derive(Clone)]
struct Gateway {
    transport: Transport,
    model: Option<String>,
}

/// All four trait objects share one authenticated client.
pub fn build(profile: &ProfileConfig, api_key: Option<&str>) -> Result<ModelBundle, ModelError> {
    let endpoint = profile
        .endpoint
        .as_deref()
        .ok_or_else(|| ModelError::Config("The aggregate profile needs an endpoint".into()))?;
    let key = api_key
        .filter(|k| !k.trim().is_empty())
        .ok_or_else(|| ModelError::Config("The aggregate profile needs an API key".into()))?;
    let gateway = Arc::new(Gateway {
        transport: Transport::new(endpoint, Some(key), "authorization")?,
        model: profile.model.clone(),
    });
    Ok(ModelBundle {
        speech: gateway.clone(),
        brain: gateway.clone(),
        motor: gateway.clone(),
        verify: gateway,
        capabilities: ModelCapabilities {
            speech_input: true,
            brain_audio_input: true,
            brain_audio_output: true,
            brain_video: true,
            continuous_motor: true,
            visual_verification: true,
            persistent_dialogue: false,
        },
    })
}

impl Gateway {
    fn exchange<T: Send + 'static>(
        &self,
        ctx: Ctx,
        path: &'static str,
        mut inputs: Input<Result<Value, ModelError>>,
        decode: fn(&Ctx, Value) -> Result<T, ModelError>,
    ) -> Output<T> {
        let client = self.clone();
        output(ctx.clone(), move |events| async move {
            let request = |input: Value| {
                json!({
                    "session_id": ctx.session_id, "generation_id":ctx.generation_id,
                    "model":client.model, "input":input
                })
            };
            // A brain "finished" closes one turn. The gateway can still have
            // more turns queued after the client has finished sending input.
            let deliver = async |value: Value| -> Result<bool, ModelError> {
                if value["type"] == "end" {
                    return Ok(true);
                }
                let finished = path == "/motor" && value["type"] == "finished";
                events.emit(decode(&ctx, value)?).await?;
                Ok(finished)
            };
            if !client.transport.websocket() {
                while let Some(input) = inputs.try_next().await? {
                    let mut records =
                        Records::send(client.transport.post(path).json(&request(input))).await?;
                    while let Some(value) = records.next().await? {
                        if deliver(value).await? {
                            return Ok(());
                        }
                    }
                }
                return Ok(());
            }

            let mut socket = client.transport.connect(path).await?;
            let mut sending = true;
            loop {
                tokio::select! {
                    input = inputs.try_next(), if sending => {
                        let input = input?.unwrap_or_else(|| {
                            sending = false;
                            json!({"type":"end"})
                        });
                        send(&mut socket, request(input)).await?;
                    }
                    message = receive(&mut socket) => {
                        let Some(value) = message? else {return Ok(())};
                        if deliver(value).await? { return Ok(()); }
                    }
                }
            }
        })
    }
}

fn read<T: DeserializeOwned>(value: Value) -> Result<T, ModelError> {
    serde_json::from_value(value).map_err(|_| invalid_response())
}

async fn observation(o: Observation) -> Result<Value, ModelError> {
    let image = jpeg(o.frame, u32::MAX).await?;
    Ok(json!({
        "observation_id":o.observation_id, "bounds":o.bounds, "monitors":o.monitors,
        "active_window":o.active_window, "pointer":o.pointer, "jpeg":image
    }))
}

impl Speech for Gateway {
    fn open(&self, ctx: Ctx, pcm: Input<Pcm>) -> Output<SpeechEvent> {
        let inputs = pcm.map(|pcm| Ok(json!({"type":"audio","pcm":pcm}))).boxed();
        self.exchange(ctx, "/speech", inputs, |_, mut value| {
            Ok(match value["type"].as_str() {
                Some("partial") => SpeechEvent::Partial(read(value["text"].take())?),
                Some("final") => SpeechEvent::Final(read(value["text"].take())?),
                Some("audio") => SpeechEvent::Audio(read(value["pcm"].take())?),
                Some("speech_started") => SpeechEvent::SpeechStarted,
                Some("speech_ended") => SpeechEvent::SpeechEnded,
                _ => return Err(invalid_response()),
            })
        })
    }
}

impl Brain for Gateway {
    fn open(&self, ctx: Ctx, input: Input<BrainInput>) -> Output<BrainEvent> {
        let inputs = input.then(|input| async move {
            Ok(match input {
                BrainInput::Text(text) => json!({"type":"text","text":text}),
                BrainInput::Audio(pcm) => json!({"type":"audio","pcm":pcm}),
                BrainInput::Observation {observation:o, scene_revision} => json!({
                    "type":"observation","observation":observation(o).await?,"scene_revision":scene_revision
                }),
                BrainInput::ToolResult{command_id,result} => json!({
                    "type":"tool_result","command_id":command_id,"result":tool_result(result)
                }),
            })
        }).boxed();
        self.exchange(ctx, "/brain", inputs, |ctx, mut value| {
            Ok(match value["type"].as_str() {
                Some("text_delta") => BrainEvent::TextDelta(read(value["text"].take())?),
                Some("audio") => BrainEvent::Audio(read(value["pcm"].take())?),
                Some("interrupted") => BrainEvent::Interrupted,
                Some("finished") => BrainEvent::Finished,
                Some("update") => {
                    let envelope: Envelope = read(value["envelope"].take())?;
                    if envelope.session_id != ctx.session_id
                        || envelope.generation_id != ctx.generation_id
                    {
                        return Err(ModelError::Protocol("Mismatched gateway generation".into()));
                    }
                    BrainEvent::Update {
                        envelope,
                        update: validated(read(value["update"].take())?)?,
                    }
                }
                _ => return Err(invalid_response()),
            })
        })
    }
}

impl Motor for Gateway {
    fn run(
        &self,
        ctx: Ctx,
        goal: MotorGoal,
        observations: Input<Observation>,
    ) -> Output<MotorEvent> {
        let inputs = observations
            .then(move |o| {
                let goal = goal.clone();
                async move { Ok(json!({"goal":goal,"observation":observation(o).await?})) }
            })
            .boxed();
        self.exchange(ctx, "/motor", inputs, |_, mut value| {
            let event = match value["type"].as_str() {
                Some("target") => MotorEvent::Target {
                    observation_id: read(value["observation_id"].take())?,
                    point: read(value["point"].take())?,
                    bounds: read(value["bounds"].take())?,
                },
                Some("samples") => MotorEvent::Samples {
                    observation_id: read(value["observation_id"].take())?,
                    timed_pointer_states: read(value["timed_pointer_states"].take())?,
                },
                Some("finished") => MotorEvent::Finished {
                    status: match value["status"].as_str() {
                        Some("completed") => MotorStatus::Completed,
                        Some("cancelled") => MotorStatus::Cancelled,
                        Some("target_not_found") => MotorStatus::TargetNotFound,
                        _ => return Err(invalid_response()),
                    },
                },
                _ => return Err(invalid_response()),
            };
            match &event {
                MotorEvent::Target { point, .. } if !valid_point(*point) => {
                    return Err(invalid_response());
                }
                MotorEvent::Samples {
                    timed_pointer_states,
                    ..
                } if timed_pointer_states
                    .iter()
                    .any(|s| !valid_point(s.state.point)) =>
                {
                    return Err(invalid_response());
                }
                _ => {}
            }
            Ok(event)
        })
    }
}

impl Verify for Gateway {
    fn assess(&self, ctx: Ctx, check: Check) -> BoxFuture<'static, Result<Verdict, ModelError>> {
        let inputs = stream::once(async move {
            let mut input = json!({
                "before": observation(check.before).await?,
                "after": observation(check.after).await?,
                "expected_effect": check.expected_effect,
                "stop_condition": check.stop_condition
            });
            match check.predicate {
                Some(OsPredicate::FocusChanged) => {
                    input["predicate"] = json!({"type":"focus_changed"})
                }
                Some(OsPredicate::WindowTitleContains(text)) => {
                    input["predicate"] = json!({"type":"window_title_contains", "text":text});
                }
                Some(OsPredicate::ClipboardMatches { .. }) | None => {}
            }
            Ok(input)
        })
        .boxed();
        let mut responses = self.exchange(ctx, "/verify", inputs, |_, v| read(v));
        async move { responses.try_next().await?.ok_or_else(invalid_response) }.boxed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gateway_requires_an_endpoint_and_an_external_credential() {
        let mut profile: ProfileConfig = toml::from_str("adapter='aggregate'").unwrap();
        assert!(matches!(
            build(&profile, Some("test")),
            Err(ModelError::Config(_))
        ));
        profile.endpoint = Some("https://gateway.example.test/v1".into());
        assert!(matches!(build(&profile, None), Err(ModelError::Config(_))));
        let error = build(&profile, Some("invalid\nprivate-value"))
            .err()
            .unwrap();
        assert!(!format!("{error:?}").contains("private-value"));
    }
}
