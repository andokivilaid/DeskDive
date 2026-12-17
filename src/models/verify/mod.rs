//! Verification only submits visual evidence when the selected policy requires it.

use std::sync::Arc;

use futures::future::BoxFuture;

use super::{
    Check, Ctx, ModelError, OsPredicate, ProfileConfig, Verdict, Verify,
    motor::{cancellable, vision},
};
use crate::desktop::Rect;

mod visual;
use visual::{Policy, Visual};

/// Use `os_then_vlx` to ask SystemOne only when local evidence is inconclusive.
/// The `systemone` profile sends every check to the worker.
pub fn build(
    profile: &ProfileConfig,
    api_key: Option<&str>,
) -> Result<Arc<dyn Verify>, ModelError> {
    policy(profile, api_key, None)
}

/// When no typed predicate is supplied, test for a change inside this
/// rectangle in virtual desktop pixels. Unrelated pixel changes are ignored.
pub fn build_with_roi(
    profile: &ProfileConfig,
    api_key: Option<&str>,
    roi: Rect,
) -> Result<Arc<dyn Verify>, ModelError> {
    policy(profile, api_key, Some(roi))
}

fn policy(
    profile: &ProfileConfig,
    api_key: Option<&str>,
    roi: Option<Rect>,
) -> Result<Arc<dyn Verify>, ModelError> {
    match profile.adapter.as_str() {
        "os" => Ok(Arc::new(Os(roi))),
        "systemone" | "os_then_vlx" => {
            let endpoint = profile.endpoint_url()?;
            Ok(Arc::new(Visual {
                http: vision::Http::new(endpoint, "systemone", profile.model.clone(), api_key)?,
                policy: if profile.adapter == "os_then_vlx" {
                    Policy::OsThenVlx
                } else {
                    Policy::SystemOne
                },
                roi,
            }))
        }
        "cloud-verify" => Ok(Arc::new(Visual {
            http: vision::Http::chat(profile, api_key)?,
            policy: Policy::Cloud,
            roi,
        })),
        other => Err(ModelError::Config(format!(
            "Unknown verifier adapter: {other}"
        ))),
    }
}

pub(crate) struct Os(pub Option<Rect>);

impl Verify for Os {
    fn assess(&self, ctx: Ctx, check: Check) -> BoxFuture<'static, Result<Verdict, ModelError>> {
        let roi = self.0;
        Box::pin(async move { cancellable(&ctx, async { Ok(evaluate(&check, roi)) }).await })
    }
}

fn verdict(matches: bool, yes: &str, no: &str) -> Verdict {
    if matches {
        Verdict::Confirmed { reason: yes.into() }
    } else {
        Verdict::Contradicted { reason: no.into() }
    }
}

fn unknown() -> Verdict {
    Verdict::Uncertain {
        reason: "Insufficient local evidence".into(),
    }
}

fn evaluate(check: &Check, roi: Option<Rect>) -> Verdict {
    match &check.predicate {
        Some(OsPredicate::WindowTitleContains(needle)) => {
            let Some(window) = &check.after.active_window else {
                return unknown();
            };
            if window.title.is_empty() || needle.trim().is_empty() {
                return unknown();
            }
            verdict(
                window.title.to_lowercase().contains(&needle.to_lowercase()),
                "Window title matches",
                "Window title does not match",
            )
        }
        Some(OsPredicate::FocusChanged) => {
            let (Some(before), Some(after)) =
                (&check.before.active_window, &check.after.active_window)
            else {
                return unknown();
            };
            let window =
                (!before.id.is_empty() && !after.id.is_empty()).then(|| before.id != after.id);
            let app = before
                .app
                .as_ref()
                .zip(after.app.as_ref())
                .map(|(a, b)| a != b);
            if window.is_none() && app.is_none() {
                return unknown();
            }
            verdict(
                window == Some(true) || app == Some(true),
                "Focus changed",
                "Focus did not change",
            )
        }
        Some(OsPredicate::ClipboardMatches {
            expected_digest,
            actual_digest,
        }) => verdict(
            expected_digest == actual_digest,
            "Clipboard matches",
            "Clipboard does not match",
        ),
        None => roi.map_or_else(unknown, |roi| pixel_change(check, roi)),
    }
}

fn pixel_change(check: &Check, roi: Rect) -> Verdict {
    let (before, after) = (&check.before, &check.after);
    if before.bounds != after.bounds || before.frame.dimensions() != after.frame.dimensions() {
        return unknown();
    }
    let Some((x, y, w, h)) = vision::frame_roi(before, roi) else {
        return unknown();
    };
    let changed = if Arc::ptr_eq(&before.frame, &after.frame) {
        false
    } else {
        let stride = before.frame.width() as usize * 4;
        let row_bytes = w as usize * 4;
        let before_raw = before.frame.as_raw();
        let after_raw = after.frame.as_raw();
        (y..y + h).any(|row| {
            let offset = row as usize * stride + x as usize * 4;
            before_raw[offset..offset + row_bytes] != after_raw[offset..offset + row_bytes]
        })
    };
    verdict(changed, "Region changed", "Region did not change")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_modes_build_offline_and_a_cloud_verifier_needs_a_destination() {
        for adapter in ["os", "os_then_vlx", "systemone"] {
            let profile = toml::from_str(&format!("adapter='{adapter}'")).unwrap();
            assert!(build(&profile, None).is_ok());
        }
        let profile = toml::from_str("adapter='cloud-verify'").unwrap();
        assert!(matches!(build(&profile, None), Err(ModelError::Config(_))));
    }
}
