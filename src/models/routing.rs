//! Resolve only active profiles. The parsed configuration never owns an API key.
use std::{collections::BTreeMap, env, fmt, fs, path::Path, sync::Arc};

use futures::{FutureExt, future::BoxFuture};
use url::Url;

use super::{
    Check, Ctx, ModelBundle, ModelCapabilities, ModelError, Verdict, Verify, aggregate, brain,
    motor, speech, verify,
};
pub use super::{ProfileConfig, Routes, RoutingConfig};

/// Local observations, direct coordinates and OS checks work without credentials.
impl Default for RoutingConfig {
    fn default() -> Self {
        Self {
            routing: Routes {
                speech: "disabled".into(),
                brain: "disabled".into(),
                motor: "direct".into(),
                verify: "os".into(),
            },
            profiles: BTreeMap::new(),
            verify_roi: None,
        }
    }
}

impl RoutingConfig {
    /// Prefer duplex speech for voice sessions and fast chat for typed commands.
    pub fn interactive(text_only: bool) -> Self {
        let mut config = Self::default();
        for (name, adapter) in [("fast", "deepseek-chat"), ("live", "gemini-live")] {
            let profile = ProfileConfig::new(adapter);
            if profile.credential_env().is_some_and(credential_present) {
                config.profiles.insert(name.into(), profile);
            }
        }
        if config.profiles.contains_key("live") && !text_only {
            config.routing.brain = "live".into();
            config.routing.speech = "passthrough".into();
        } else if config.profiles.contains_key("fast") {
            config.routing.brain = "fast".into();
        } else if config.profiles.contains_key("live") {
            config.routing.brain = "live".into();
        }
        config
    }

    pub fn from_toml_str(source: &str) -> Result<Self, ModelError> {
        // toml::de::Error includes the offending line, which may contain a literal key.
        let config: Self = toml::from_str(source).map_err(|error: toml::de::Error| {
            let line = error
                .span()
                .map_or(1, |s| source[..s.start].matches('\n').count() + 1);
            ModelError::Config(format!("Routing TOML error near line {line}"))
        })?;
        for profile in config.profiles.values() {
            validate(profile)?;
        }
        if config
            .verify_roi
            .is_some_and(|r| r.width == 0 || r.height == 0)
        {
            return Err(ModelError::Config(
                "Verification region must have positive dimensions".into(),
            ));
        }
        Ok(config)
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, ModelError> {
        let source = fs::read_to_string(path)
            .map_err(|e| ModelError::Config(format!("Cannot read routing file ({})", e.kind())))?;
        Self::from_toml_str(&source)
    }

    fn profile(&self, name: &str) -> Result<ProfileConfig, ModelError> {
        match name {
            "disabled" | "passthrough" | "direct" | "os" => Ok(ProfileConfig::new(name)),
            _ => self
                .profiles
                .get(name)
                .cloned()
                .ok_or_else(|| ModelError::Config(format!("Unknown model profile '{name}'"))),
        }
    }
}

fn validate(profile: &ProfileConfig) -> Result<(), ModelError> {
    if let Some(name) = &profile.api_key_env
        && (name.is_empty()
            || name.starts_with(|c: char| c.is_ascii_digit())
            || !name.bytes().all(|b| b == b'_' || b.is_ascii_alphanumeric()))
    {
        return Err(ModelError::Config(
            "Expected an environment variable name".into(),
        ));
    }
    if let Some(endpoint) = &profile.endpoint {
        brain::transport::parse_endpoint(endpoint)?;
    }
    Ok(())
}

struct Secret(String);

impl fmt::Debug for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("[REDACTED]")
    }
}

fn file_value(source: &str, variable: &str) -> Option<String> {
    source.lines().find_map(|line| {
        let line = line.trim();
        let line = line.strip_prefix("export ").unwrap_or(line);
        let (key, value) = line.split_once('=')?;
        if key.trim() != variable {
            return None;
        }
        let value = value.trim();
        let value = match value.chars().next()? {
            quote @ ('"' | '\'') => value[1..].strip_suffix(quote)?,
            _ => value,
        };
        (!value.trim().is_empty()).then(|| value.to_owned())
    })
}

impl ProfileConfig {
    fn new(adapter: &str) -> Self {
        Self {
            adapter: adapter.into(),
            model: None,
            endpoint: None,
            api_key_env: None,
            thinking: None,
            reasoning_effort: None,
            voice: None,
        }
    }

    /// The same source name is used by the client and by diagnostics.
    pub fn credential_env(&self) -> Option<&str> {
        if let Some(variable) = self.api_key_env.as_deref() {
            return Some(variable);
        }
        Some(match self.adapter.as_str() {
            "deepseek-chat" => "DEEPSEEK_API_KEY",
            "gemini-live" => "GEMINI_API_KEY",
            "anthropic" => "ANTHROPIC_API_KEY",
            "cerebras" => "CEREBRAS_API_KEY",
            "aggregate" => "DESKDIVE_ROUTER_KEY",
            // Compatible local servers commonly run without authentication.
            // Never send the default OpenAI key to a custom compatible host.
            "openai-compat"
            | "openai-responses"
            | "openai-transcription"
            | "openai-transcribe"
            | "openai-stt"
                if self.endpoint.as_deref().is_none_or(|url| {
                    Url::parse(url).is_ok_and(|u| u.host_str() == Some("api.openai.com"))
                }) =>
            {
                "OPENAI_API_KEY"
            }
            _ => return None,
        })
    }

    pub fn endpoint_url(&self) -> Result<&str, ModelError> {
        self.endpoint
            .as_deref()
            .or(match self.adapter.as_str() {
                "deepseek-chat" => Some("https://api.deepseek.com"),
                "gemini-live" => Some("wss://generativelanguage.googleapis.com"),
                "openai-compat"
                | "openai-responses"
                | "openai-transcription"
                | "openai-transcribe"
                | "openai-stt" => Some("https://api.openai.com/v1"),
                "anthropic" => Some("https://api.anthropic.com/v1"),
                "cerebras" => Some("https://api.cerebras.ai/v1"),
                "ollama" => Some("http://127.0.0.1:11434"),
                "vla-msgpack" => Some("ws://127.0.0.1:8765/ws"),
                "systemone" | "os_then_vlx" => Some("http://127.0.0.1:8000/v1/systemone"),
                _ => None,
            })
            .ok_or_else(|| ModelError::Config("A model endpoint is required".into()))
    }
}

fn secret(variable: &str) -> Option<Secret> {
    env::var(variable)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            let home = env::home_dir()?;
            let source = fs::read_to_string(home.join(".config/deskdive/env")).ok()?;
            file_value(&source, variable)
        })
        .map(Secret)
}

pub fn credential_present(variable: &str) -> bool {
    secret(variable).is_some()
}

/// Test the same network path as the WebSocket transport without sending a request.
pub async fn endpoint_reachable(url: &Url) -> bool {
    matches!(
        tokio::time::timeout(
            std::time::Duration::from_secs(3),
            brain::transport::connect_tcp(url)
        )
        .await,
        Ok(Ok(_))
    )
}

fn resolve_key(name: &str, profile: &ProfileConfig) -> Result<Option<Secret>, ModelError> {
    let Some(variable) = profile.credential_env() else {
        return Ok(None);
    };
    secret(variable)
        .map(Some)
        .ok_or_else(|| ModelError::MissingEnv {
            variable: variable.into(),
            profile: name.into(),
        })
}

struct DisabledVerify;

impl Verify for DisabledVerify {
    fn assess(&self, _ctx: Ctx, _check: Check) -> BoxFuture<'static, Result<Verdict, ModelError>> {
        async {
            Ok(Verdict::Uncertain {
                reason: "Verification disabled".into(),
            })
        }
        .boxed()
    }
}

struct Selected {
    profile: ProfileConfig,
    key: Option<Secret>,
    gateway: Option<ModelBundle>,
}

impl Selected {
    fn key(&self) -> Option<&str> {
        self.key.as_ref().map(|key| key.0.as_str())
    }
}

/// Resolve credentials and construct each selected gateway once. A caller
/// can build a replacement bundle before dropping the currently active one.
pub fn build_models(config: &RoutingConfig) -> Result<ModelBundle, ModelError> {
    let routes = &config.routing;
    let mut active = BTreeMap::new();
    for name in [&routes.speech, &routes.brain, &routes.motor, &routes.verify] {
        if active.contains_key(name) {
            continue;
        }
        let profile = config.profile(name)?;
        validate(&profile)?;
        let key = resolve_key(name, &profile)?;
        let gateway = if profile.adapter == "aggregate" {
            Some(aggregate::build(
                &profile,
                key.as_ref().map(|k| k.0.as_str()),
            )?)
        } else {
            None
        };
        active.insert(
            name,
            Selected {
                profile,
                key,
                gateway,
            },
        );
    }
    let speech_route = &active[&routes.speech];
    let brain_route = &active[&routes.brain];
    let motor_route = &active[&routes.motor];
    let verify_route = &active[&routes.verify];
    if config.verify_roi.is_some()
        && matches!(
            verify_route.profile.adapter.as_str(),
            "aggregate" | "disabled"
        )
    {
        return Err(ModelError::Config(
            "A verification region requires a local verification policy".into(),
        ));
    }

    let motor_mode = match motor_route.profile.adapter.as_str() {
        "direct" => brain::MotorMode::Direct,
        "openai-grounding" | "vla-msgpack" => brain::MotorMode::Grounded,
        _ => brain::MotorMode::Unspecified,
    };
    let live = matches!(
        brain_route.profile.adapter.as_str(),
        "gemini-live" | "aggregate"
    );
    Ok(ModelBundle {
        speech: match &speech_route.gateway {
            Some(g) => g.speech.clone(),
            // One duplex Live session must receive the actual microphone PCM.
            // A second Live socket would feed its spoken replies into the first.
            None if routes.speech == routes.brain
                && brain_route.profile.adapter == "gemini-live" =>
            {
                Arc::new(speech::Passthrough)
            }
            None => speech::build(&speech_route.profile, speech_route.key())?,
        },
        brain: match &brain_route.gateway {
            Some(g) => g.brain.clone(),
            None => brain::build_with_motor(&brain_route.profile, brain_route.key(), motor_mode)?,
        },
        motor: match &motor_route.gateway {
            Some(g) => g.motor.clone(),
            None => motor::build(&motor_route.profile, motor_route.key())?,
        },
        verify: match &verify_route.gateway {
            Some(g) => g.verify.clone(),
            None if verify_route.profile.adapter == "disabled" => Arc::new(DisabledVerify),
            None => {
                if let Some(roi) = config.verify_roi {
                    verify::build_with_roi(&verify_route.profile, verify_route.key(), roi)?
                } else {
                    verify::build(&verify_route.profile, verify_route.key())?
                }
            }
        },
        capabilities: ModelCapabilities {
            speech_input: speech_route.profile.adapter != "disabled",
            brain_audio_input: live,
            brain_audio_output: live,
            brain_video: live,
            continuous_motor: matches!(
                motor_route.profile.adapter.as_str(),
                "vla-msgpack" | "aggregate"
            ),
            visual_verification: !matches!(
                verify_route.profile.adapter.as_str(),
                "disabled" | "os"
            ),
            persistent_dialogue: brain_route.profile.adapter == "gemini-live",
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolved_credentials_are_redacted() {
        assert_eq!(format!("{:?}", Secret("hidden".into())), "[REDACTED]");
    }
}
