//! Messages API. Tool inputs arrive as JSON fragments indexed by content block.
use reqwest::RequestBuilder;
use serde_json::{Value, json};

use super::{
    ModelError,
    chat::Reply,
    transport::{Transport, invalid_response},
};

pub(super) fn request(transport: &Transport, mut body: Value) -> RequestBuilder {
    body["max_tokens"] = json!(4096);
    transport
        .post("/messages")
        .header("anthropic-version", "2023-06-01")
        .json(&body)
}

fn start(
    reply: &mut Reply,
    index: u64,
    explicit_index: bool,
    block: &Value,
) -> Result<(), ModelError> {
    match block["type"].as_str() {
        Some("text") => reply
            .text
            .push_str(block["text"].as_str().unwrap_or_default()),
        Some("tool_use") => {
            if reply.calls.contains_key(&index) || (!explicit_index && !reply.calls.is_empty()) {
                return Err(invalid_response());
            }
            let call = reply.calls.entry(index).or_default();
            call.id = block["id"].as_str().ok_or_else(invalid_response)?.into();
            call.name = block["name"].as_str().ok_or_else(invalid_response)?.into();
            if block["input"]
                .as_object()
                .is_some_and(|map| !map.is_empty())
            {
                call.arguments = block["input"].to_string();
            }
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn absorb(reply: &mut Reply, record: &Value) -> Result<bool, ModelError> {
    let (index, explicit_index) = match record.get("index") {
        Some(v) if !v.is_null() => (v.as_u64().ok_or_else(invalid_response)?, true),
        _ => (0, false),
    };
    let delta = &record["delta"];
    match record["type"].as_str() {
        Some("content_block_start") => {
            start(reply, index, explicit_index, &record["content_block"])?
        }
        Some("content_block_delta") => match delta["type"].as_str() {
            Some("text_delta") => reply
                .text
                .push_str(delta["text"].as_str().ok_or_else(invalid_response)?),
            Some("input_json_delta") => {
                let call = reply.calls.get_mut(&index).ok_or_else(invalid_response)?;
                call.arguments.push_str(
                    delta["partial_json"]
                        .as_str()
                        .ok_or_else(invalid_response)?,
                );
            }
            _ => {}
        },
        Some("content_block_stop") => {
            if let Some(call) = reply.calls.get_mut(&index)
                && call.arguments.is_empty()
            {
                call.arguments = "{}".into();
            }
        }
        Some("message_delta") if delta["stop_reason"] == "max_tokens" => {
            return Err(ModelError::Protocol("Incomplete Messages response".into()));
        }
        Some("message_stop") => return Ok(true),
        _ => {}
    }
    Ok(false)
}

pub(super) fn assistant(reply: &Reply) -> Result<Value, ModelError> {
    let mut content = Vec::new();
    if !reply.text.is_empty() {
        content.push(json!({"type":"text","text":reply.text}));
    }
    for call in reply.calls.values() {
        content.push(json!({"type":"tool_use","id":call.id,"name":call.name,"input":call.args()?}));
    }
    Ok(json!({"role":"assistant","content":content}))
}
