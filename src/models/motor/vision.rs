//! Shared HTTP and image handling for the two visual model roles.
use base64::{Engine, engine::general_purpose::STANDARD};
use image::{
    ExtendedColorType, ImageEncoder, RgbaImage,
    codecs::png::{CompressionType, FilterType as PngFilterType, PngEncoder},
};
use reqwest::{
    Client, Url,
    header::{AUTHORIZATION, HeaderMap, HeaderValue},
};
use serde_json::{Value, json};

use crate::desktop::{Observation, Rect};
use crate::models::{ModelError, ProfileConfig};

/// Map inclusive source pixel endpoints into a possibly reduced capture.
pub fn frame_roi(obs: &Observation, roi: Rect) -> Option<(u32, u32, u32, u32)> {
    fn axis(origin: i32, length: u32, start: i32, size: u32, pixels: u32) -> Option<(u32, u32)> {
        let first = u32::try_from(origin.checked_sub(start)?).ok()?;
        let last = first.checked_add(length.checked_sub(1)?)?;
        if last >= size || pixels == 0 {
            return None;
        }
        let scale = f64::from(pixels - 1) / f64::from((size - 1).max(1));
        let first = (f64::from(first) * scale).round() as u32;
        let last = (f64::from(last) * scale).round() as u32;
        Some((first, last - first + 1))
    }
    let bounds = obs.bounds;
    let (x, w) = axis(roi.x, roi.width, bounds.x, bounds.width, obs.frame.width())?;
    let (y, h) = axis(
        roi.y,
        roi.height,
        bounds.y,
        bounds.height,
        obs.frame.height(),
    )?;
    Some((x, y, w, h))
}

#[derive(Clone)]
pub struct Http {
    client: Client,
    endpoint: Url,
    pub(in crate::models) model: Option<String>,
}

impl Http {
    pub fn chat(profile: &ProfileConfig, key: Option<&str>) -> Result<Self, ModelError> {
        let url = profile
            .endpoint
            .as_deref()
            .ok_or_else(|| ModelError::Config("A vision endpoint is required".into()))?;
        Self::new(url, "chat/completions", profile.model.clone(), key)
    }

    pub fn new(
        url: &str,
        resource: &str,
        model: Option<String>,
        key: Option<&str>,
    ) -> Result<Self, ModelError> {
        let mut endpoint = Url::parse(url)
            .ok()
            .filter(|url| matches!(url.scheme(), "http" | "https") && url.has_host())
            .ok_or_else(|| ModelError::Config("Invalid HTTP vision endpoint".into()))?;
        let path = endpoint.path().trim_end_matches('/');
        let path = if path.is_empty() {
            format!("/v1/{resource}")
        } else if path.ends_with("/v1") {
            format!("{path}/{resource}")
        } else {
            path.to_owned()
        };
        endpoint.set_path(&path);
        let mut headers = HeaderMap::new();
        if let Some(key) = key {
            let mut auth = HeaderValue::from_str(&format!("Bearer {key}"))
                .map_err(|_| ModelError::Config("Invalid vision credential".into()))?;
            auth.set_sensitive(true);
            headers.insert(AUTHORIZATION, auth);
        }
        let client = Client::builder()
            .default_headers(headers)
            .redirect(reqwest::redirect::Policy::none())
            .tcp_nodelay(true)
            .build()
            .map_err(transport)?;
        Ok(Self {
            client,
            endpoint,
            model,
        })
    }

    pub async fn post(&self, body: Value) -> Result<Value, ModelError> {
        let response = self
            .client
            .post(self.endpoint.clone())
            .json(&body)
            .send()
            .await
            .map_err(transport)?;
        if !response.status().is_success() {
            return Err(ModelError::Transport(format!(
                "Vision HTTP {}",
                response.status()
            )));
        }
        response.json().await.map_err(|err| {
            if err.is_decode() {
                ModelError::Protocol("Invalid vision JSON".into())
            } else {
                transport(err)
            }
        })
    }

    pub async fn structured(
        &self,
        prompt: String,
        images: Vec<String>,
    ) -> Result<Value, ModelError> {
        let mut content = vec![json!({"type": "text", "text": prompt})];
        content.extend(
            images
                .into_iter()
                .map(|url| json!({"type":"image_url", "image_url":{"url":url}})),
        );
        let mut body = json!({
            "messages": [{"role":"user","content":content}],
            "response_format": {"type":"json_object"},
            "temperature": 0,
            "stream": false,
        });
        if let Some(model) = &self.model {
            body["model"] = json!(model);
        }
        let mut response = self.post(body).await?;
        if let Some(ms) = response
            .pointer("/usage/latency_ms")
            .and_then(Value::as_f64)
            && ms >= 0.
        {
            super::telemetry::record(|trace| trace.server_latency_ms = Some(ms));
        }
        if response.get("choices").is_none() {
            // Some local endpoints return the requested JSON object directly.
            return Ok(response);
        }
        let content = response
            .pointer_mut("/choices/0/message/content")
            .map(Value::take)
            .ok_or_else(|| ModelError::Protocol("Missing vision answer".into()))?;
        match content {
            Value::String(text) => {
                let text = text.trim();
                let text = text
                    .strip_prefix("<think>")
                    .and_then(|body| body.split_once("</think>"))
                    .map_or(text, |(_, answer)| answer.trim_start());
                let text = text
                    .strip_prefix("```json")
                    .or_else(|| text.strip_prefix("```"))
                    .and_then(|s| s.strip_suffix("```"))
                    .unwrap_or(text);
                serde_json::from_str(text)
                    .map_err(|_| ModelError::Protocol("Expected a JSON vision answer".into()))
            }
            Value::Object(_) | Value::Array(_) => Ok(content),
            _ => Err(ModelError::Protocol("Missing vision answer".into())),
        }
    }
}

fn transport(err: reqwest::Error) -> ModelError {
    ModelError::Transport(err.without_url().to_string())
}

pub(crate) fn encode_png(frame: &RgbaImage) -> Result<Vec<u8>, image::ImageError> {
    let (width, height) = frame.dimensions();
    let capacity = ((width as usize * height as usize) / 2).max(4096);
    let mut encoded = Vec::with_capacity(capacity);
    PngEncoder::new_with_quality(&mut encoded, CompressionType::Fast, PngFilterType::Sub)
        .write_image(frame, width, height, ExtendedColorType::Rgba8)?;
    Ok(encoded)
}

pub fn png_url(frame: &RgbaImage) -> Result<String, ModelError> {
    const PREFIX: &str = "data:image/png;base64,";
    let encoded = encode_png(frame)
        .map_err(|_| ModelError::Config("Cannot encode observation as PNG".into()))?;
    let mut data = String::with_capacity(PREFIX.len() + encoded.len().div_ceil(3) * 4);
    data.push_str(PREFIX);
    STANDARD.encode_string(encoded, &mut data);
    Ok(data)
}
