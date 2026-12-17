use std::sync::Arc;

use futures::future::BoxFuture;
use serde_json::{Value, json};

use super::{Check, Ctx, ModelError, Rect, Verdict, Verify, cancellable, evaluate, vision};
use crate::models::motor::telemetry;

#[derive(Clone, Copy)]
pub(super) enum Policy {
    SystemOne,
    OsThenVlx,
    Cloud,
}

#[derive(Clone)]
pub(super) struct Visual {
    pub http: vision::Http,
    pub policy: Policy,
    pub roi: Option<Rect>,
}

impl Verify for Visual {
    fn assess(&self, ctx: Ctx, check: Check) -> BoxFuture<'static, Result<Verdict, ModelError>> {
        let visual = self.clone();
        Box::pin(async move { cancellable(&ctx, visual.assess_visual(check)).await })
    }
}

impl Visual {
    async fn assess_visual(&self, check: Check) -> Result<Verdict, ModelError> {
        if matches!(self.policy, Policy::OsThenVlx) || self.roi.is_some() {
            let local = evaluate(&check, self.roi);
            if !matches!(local, Verdict::Uncertain { .. }) {
                return Ok(local);
            }
        }
        telemetry::record(|trace| {
            trace.adapter = Some(if matches!(self.policy, Policy::Cloud) {
                "cloud-verify"
            } else {
                "systemone"
            });
            trace.model = self.http.model.clone();
        });
        let effect = check.expected_effect.trim();
        let stop = check.stop_condition.as_deref().unwrap_or(effect).trim();
        if effect.is_empty() || stop.is_empty() {
            return Err(ModelError::Config(
                "Expected a nonempty verification question".into(),
            ));
        }
        // Never serialize Check or forward OS metadata and clipboard digests.
        let before = check.before.frame;
        let after = check.after.frame;
        let (before, after) = if Arc::ptr_eq(&before, &after) {
            let encoded = tokio::task::spawn_blocking(move || vision::png_url(&before))
                .await
                .map_err(|_| ModelError::Unavailable("Image encoder stopped".into()))??;
            (encoded.clone(), encoded)
        } else {
            let enc_before = tokio::task::spawn_blocking(move || vision::png_url(&before));
            let enc_after = tokio::task::spawn_blocking(move || vision::png_url(&after));
            let (before, after) = tokio::try_join!(enc_before, enc_after)
                .map_err(|_| ModelError::Unavailable("Image encoder stopped".into()))?;
            (before?, after?)
        };
        if matches!(self.policy, Policy::Cloud) {
            let prompt = format!(
                "Compare the before and after screenshots in that order. Expected effect: {effect:?}. \
                 Stop condition: {stop:?}. Return a JSON object with a verdict \
                 (confirmed, contradicted or uncertain) for the effect and a brief reason."
            );
            let response = self.http.structured(prompt, vec![before, after]).await?;
            return cloud(response);
        }
        let response = self
            .http
            .post(json!({
                "state": {"goal": effect},
                "before": before, "after": after,
                "questions": {"effect": {"noul": effect}, "stop": {"noul": stop}}
            }))
            .await?;
        systemone(&response)
    }
}

fn cloud(response: Value) -> Result<Verdict, ModelError> {
    let invalid = || ModelError::Protocol("Invalid cloud verification verdict".into());
    let Some(label) = response.get("verdict") else {
        return serde_json::from_value(response).map_err(|_| invalid());
    };
    let reason = response["reason"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(invalid)?
        .to_owned();
    match label
        .as_str()
        .ok_or_else(invalid)?
        .to_ascii_lowercase()
        .as_str()
    {
        "confirmed" => Ok(Verdict::Confirmed { reason }),
        "contradicted" => Ok(Verdict::Contradicted { reason }),
        "uncertain" => Ok(Verdict::Uncertain { reason }),
        _ => Err(invalid()),
    }
}

fn systemone(response: &Value) -> Result<Verdict, ModelError> {
    let answer = |name: &str| {
        response["answers"][name]["noul"]
            .as_f64()
            .filter(|n| (0.0..=1.0).contains(n))
            .ok_or_else(|| ModelError::Protocol(format!("Invalid SystemOne {name} probability")))
    };
    let effect = answer("effect")?;
    let stop = answer("stop")?;
    let latency = response["usage"]["latency_ms"]
        .as_f64()
        .filter(|value| value.is_finite() && *value >= 0.)
        .ok_or_else(|| ModelError::Protocol("Invalid SystemOne latency".into()))?;
    telemetry::record(|trace| trace.server_latency_ms = Some(latency));
    // An action can succeed while the larger task still needs more steps.
    let reason =
        format!("Effect probability {effect}, stop probability {stop}, latency {latency} ms");
    Ok(if effect >= 0.8 {
        Verdict::Confirmed { reason }
    } else if effect <= 0.2 {
        Verdict::Contradicted { reason }
    } else {
        Verdict::Uncertain { reason }
    })
}
