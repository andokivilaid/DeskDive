//! Motor streams are scoped to a single generation and never inject input.

use std::sync::Arc;

use futures::{StreamExt, TryStreamExt, stream};
use serde::Deserialize;
use tokio::time::{Instant, sleep_until};

use super::{
    Ctx, Input, ModelError, Motor, MotorEvent, MotorGoal, MotorStatus, Output, ProfileConfig,
    Target,
};
use crate::desktop::{NormPoint, Observation, Rect};

mod dexter;
mod grounding;
pub(crate) mod telemetry;
pub(crate) mod vision;

/// A query can also specify absolute desktop pixels as `{"bounds": Rect}`,
/// or restrict an image request with `{"query": "...", "roi": Rect}`.
pub fn build(profile: &ProfileConfig, api_key: Option<&str>) -> Result<Arc<dyn Motor>, ModelError> {
    match profile.adapter.as_str() {
        "direct" => Ok(Arc::new(Grounder(None))),
        "openai-grounding" => Ok(Arc::new(Grounder(Some(vision::Http::chat(
            profile, api_key,
        )?)))),
        "vla-msgpack" => Ok(Arc::new(dexter::Dexter::new(profile, api_key)?)),
        other => Err(ModelError::Config(format!(
            "Unknown motor adapter: {other}"
        ))),
    }
}

pub(crate) async fn cancellable<T>(
    ctx: &Ctx,
    work: impl Future<Output = Result<T, ModelError>>,
) -> Result<T, ModelError> {
    check_context(ctx)?;
    tokio::select! {
        biased;
        _ = ctx.cancellation_token.cancelled() => Err(ModelError::Cancelled),
        _ = sleep_until(ctx.deadline) => Err(ModelError::DeadlineExceeded),
        result = work => {
            check_context(ctx)?;
            result
        }
    }
}

fn check_context(ctx: &Ctx) -> Result<(), ModelError> {
    if ctx.cancellation_token.is_cancelled() {
        Err(ModelError::Cancelled)
    } else if Instant::now() >= ctx.deadline {
        Err(ModelError::DeadlineExceeded)
    } else {
        Ok(())
    }
}

fn valid_point(point: NormPoint) -> bool {
    (0.0..=1.0).contains(&point.x) && (0.0..=1.0).contains(&point.y)
}

#[derive(Clone)]
struct Grounder(Option<vision::Http>);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExplicitBounds {
    bounds: Rect,
}

fn explicit_bounds(query: &str) -> Option<Rect> {
    serde_json::from_str::<ExplicitBounds>(query)
        .ok()
        .map(|value| value.bounds)
}

pub(crate) fn is_explicit(target: &Target) -> bool {
    match target {
        Target::Point(_) => true,
        Target::Query(query) => explicit_bounds(query).is_some(),
    }
}

fn center(bounds: Rect, screen: Rect) -> Result<NormPoint, ModelError> {
    let axis = |origin: i32, length: u32, start: i32, size: u32| {
        let offset = i64::from(origin) - i64::from(start);
        if length == 0 || offset < 0 || offset + i64::from(length) > i64::from(size) {
            return Err(ModelError::Config(
                "Target bounds outside the observation".into(),
            ));
        }
        Ok((offset as f64 + f64::from(length - 1) / 2.) / f64::from((size - 1).max(1)))
    };
    Ok(NormPoint {
        x: axis(bounds.x, bounds.width, screen.x, screen.width)?,
        y: axis(bounds.y, bounds.height, screen.y, screen.height)?,
    })
}

pub(crate) fn resolve_explicit(
    target: &Target,
    screen: Rect,
) -> Result<Option<(NormPoint, Option<Rect>)>, ModelError> {
    match target {
        Target::Point(p) if valid_point(*p) => Ok(Some((*p, None))),
        Target::Point(_) => Err(ModelError::Config("Invalid normalized point".into())),
        Target::Query(query) => {
            let Some(bounds) = explicit_bounds(query) else {
                return Ok(None);
            };
            Ok(Some((center(bounds, screen)?, Some(bounds))))
        }
    }
}

impl Grounder {
    async fn locate(
        &self,
        goal: MotorGoal,
        mut observations: Input<Observation>,
    ) -> Result<Vec<MotorEvent>, ModelError> {
        let missing = || {
            vec![MotorEvent::Finished {
                status: MotorStatus::TargetNotFound,
            }]
        };
        let Some(obs) = observations.next().await else {
            return Ok(missing());
        };
        let targets = match goal {
            MotorGoal::Locate { query }
            | MotorGoal::Move { query }
            | MotorGoal::Click { query, .. }
            | MotorGoal::Scroll { target: query, .. } => vec![query],
            MotorGoal::Drag { from, to } => vec![from, to],
        };
        // Publish a drag only after both endpoints have been resolved on the same frame.
        let mut events = Vec::with_capacity(targets.len() + 1);
        for target in targets {
            let (point, bounds) = if let Some(location) = resolve_explicit(&target, obs.bounds)? {
                location
            } else if let (Some(client), Target::Query(query)) = (&self.0, target) {
                let Some(location) = grounding::locate(client, &obs, &query).await? else {
                    return Ok(missing());
                };
                location
            } else {
                return Ok(missing());
            };
            events.push(MotorEvent::Target {
                observation_id: obs.observation_id,
                point,
                bounds,
            });
        }
        events.push(MotorEvent::Finished {
            status: MotorStatus::Completed,
        });
        Ok(events)
    }
}

impl Motor for Grounder {
    fn run(
        &self,
        ctx: Ctx,
        goal: MotorGoal,
        observations: Input<Observation>,
    ) -> Output<MotorEvent> {
        telemetry::record(|trace| {
            trace.adapter = Some(if self.0.is_some() {
                "openai-grounding"
            } else {
                "direct"
            });
            trace.model = self.0.as_ref().and_then(|client| client.model.clone());
        });
        let grounder = self.clone();
        stream::once(async move {
            let events = cancellable(&ctx, grounder.locate(goal, observations)).await?;
            Ok(stream::try_unfold(
                (ctx, events.into_iter()),
                |(ctx, mut events)| async move {
                    let Some(event) = events.next() else {
                        return Ok(None);
                    };
                    check_context(&ctx)?;
                    Ok(Some((event, (ctx, events))))
                },
            ))
        })
        .try_flatten()
        .boxed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_selects_the_transport_and_rejects_mismatched_schemes() {
        let mut profile: ProfileConfig = toml::from_str("adapter='vla-msgpack'").unwrap();
        assert!(build(&profile, None).is_ok());
        profile.endpoint = Some("https://example.invalid/v1".into());
        assert!(matches!(build(&profile, None), Err(ModelError::Config(_))));
        profile.adapter = "openai-grounding".into();
        assert!(build(&profile, None).is_ok());
        profile.endpoint = Some("ws://example.invalid/ws".into());
        assert!(matches!(build(&profile, None), Err(ModelError::Config(_))));
    }
}
