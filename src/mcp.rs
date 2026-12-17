//! Line-delimited JSON-RPC. Only the transport writes to stdout.
use std::collections::VecDeque;

use base64::{Engine, engine::general_purpose::STANDARD};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Value, json};
use thiserror::Error;
use tokio::io::{self, AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};

use crate::{
    control::{
        self, Action, ControlError, ControlHandle, ControlStatus, Envelope, ResultMsg,
        SessionState, Update,
    },
    desktop::{CaptureRequest, Observation},
    overlay::OverlayShape,
    ui_copy::ERR_MCP_BLOCKED,
};

#[derive(Debug, Error)]
pub enum McpError {
    #[error("MCP is unavailable")]
    Unavailable,
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Control(#[from] ControlError),
}

/// All desktop requests go through the owner. Stdout is reserved for JSON-RPC.
pub async fn serve_stdio(control: ControlHandle) -> Result<(), McpError> {
    serve_rw(control, BufReader::new(io::stdin()), io::stdout()).await
}

enum Packet {
    Request(Value),
    Response(Vec<u8>),
}

impl Packet {
    fn calls(&self, tool: &str) -> bool {
        matches!(self, Packet::Request(value)
            if value["method"] == "tools/call" && value["params"]["name"] == tool)
    }
}

/// Run the stdio protocol on any pair of asynchronous streams.
pub async fn serve_rw(
    control: ControlHandle,
    mut reader: impl AsyncBufRead + Unpin,
    mut writer: impl AsyncWrite + Unpin,
) -> Result<(), McpError> {
    let mut line = Vec::new();
    let mut queued = VecDeque::<Packet>::new();
    let mut eof = false;
    loop {
        let packet = match queued.pop_front() {
            Some(packet) => packet,
            None if eof => break,
            None => {
                if reader.read_until(b'\n', &mut line).await? == 0 {
                    break;
                }
                decode(&mut line)
            }
        };
        // Keep ordinary requests and responses ordered. A stop must still reach
        // the owner while a slow action or capture is waiting on the same pipe.
        let active = frame(&control, packet);
        tokio::pin!(active);
        let response = loop {
            tokio::select! {
                biased;
                response = &mut active => break response,
                read = reader.read_until(b'\n', &mut line), if !eof && queued.len() < 32 => {
                    if read? == 0 { eof = true; continue; }
                    let mut next = decode(&mut line);
                    if next.calls("session_stop")
                        && !matches!(control.status().await?.state, SessionState::Paused | SessionState::Terminated | SessionState::Editing)
                        && !queued.iter().any(|r| r.calls("session_resume")) {
                        let Some(reply) = frame(&control, next).await else { continue; };
                        next = Packet::Response(reply);
                    }
                    queued.push_back(next);
                }
            }
        };
        if let Some(response) = response {
            writer.write_all(&response).await?;
            writer.flush().await?;
        }
    }
    Ok(())
}

fn encode_json(value: &Value) -> Vec<u8> {
    let mut encoded = serde_json::to_vec(value).expect("JSON-RPC response serializes");
    encoded.push(b'\n');
    encoded
}

fn decode(line: &mut Vec<u8>) -> Packet {
    let request = match serde_json::from_slice(line) {
        Ok(value) => Packet::Request(value),
        Err(_) => Packet::Response(encode_json(
            &json!({"jsonrpc":"2.0","id":null,"error":error(-32700,"Parse error")}),
        )),
    };
    line.clear();
    request
}

fn error(code: i32, message: impl Into<String>) -> Value {
    json!({"code": code, "message": message.into()})
}

async fn frame(control: &ControlHandle, packet: Packet) -> Option<Vec<u8>> {
    let request = match packet {
        Packet::Request(request) => request,
        Packet::Response(response) => return Some(response),
    };
    let id = request.get("id");
    let method = request.get("method").and_then(Value::as_str);
    if request["jsonrpc"] != "2.0"
        || method.is_none()
        || id.is_some_and(|id| !id.is_string() && !id.is_i64() && !id.is_u64())
    {
        return Some(encode_json(
            &json!({"jsonrpc":"2.0","id":null,"error":error(-32600,"Invalid Request")}),
        ));
    }
    // Notifications carry no id. In particular, never run a fire-and-forget mutation.
    let id = id?;
    let params = request.get("params").cloned().unwrap_or_else(|| json!({}));
    let response = match dispatch(control, id, method?, params).await {
        Ok(Encoded::Raw(bytes)) => bytes,
        Ok(Encoded::Json(result)) => {
            encode_json(&json!({"jsonrpc":"2.0", "id":id, "result":result}))
        }
        Err(error) => encode_json(&json!({"jsonrpc":"2.0", "id":id, "error":error})),
    };
    Some(response)
}

enum Encoded {
    Json(Value),
    Raw(Vec<u8>),
}

async fn dispatch(
    control: &ControlHandle,
    id: &Value,
    method: &str,
    params: Value,
) -> Result<Encoded, Value> {
    if !params.is_object() {
        return Err(error(-32602, "Invalid params"));
    }
    match method {
        "initialize" => {
            let version = params["protocolVersion"]
                .as_str()
                .filter(|v| matches!(*v, "2024-11-05" | "2025-03-26" | "2025-06-18"))
                .unwrap_or("2025-11-25");
            Ok(Encoded::Json(json!({
                "protocolVersion":version,
                "capabilities":{"tools":{"listChanged":false}},
                "serverInfo":{"name":"deskdive","version":env!("CARGO_PKG_VERSION")}
            })))
        }
        "ping" => Ok(Encoded::Json(json!({}))),
        "tools/call" => call(control, id, params).await,
        "tools/list" => Ok(Encoded::Json(json!({"tools":tools()}))),
        _ => Err(error(-32601, "Method not found")),
    }
}

fn tools() -> Value {
    let number = json!({"type":"integer","minimum":0});
    let text = json!({"type":"string"});
    let point = json!({
        "type":"object","required":["x","y"],
        "properties":{"x":{"type":"number","minimum":0,"maximum":1},"y":{"type":"number","minimum":0,"maximum":1}}
    });
    let target = json!({"type":"object","minProperties":1,"maxProperties":1,"additionalProperties":false,
        "properties":{"point":point,"query":text}});
    let rect = json!({"type":"object","required":["x","y","width","height"],
        "properties":{"x":{"type":"integer"},"y":{"type":"integer"},"width":number,"height":number}});
    let envelope = json!({
        "type":"object","required":["session_id","generation_id","seq","command_id","scene_revision"],
        "properties":{"session_id":text,"generation_id":number,"seq":number,"command_id":text,
            "observation_id":{"type":["integer","null"]},"scene_revision":number}
    });
    let circle = json!({"type":"object","required":["center","radius_px"],"properties":{"center":point,"radius_px":{"type":"number","exclusiveMinimum":0}}});
    let box_shape = json!({"type":"object","required":["bounds"],"properties":{"bounds":rect}});
    let arrow =
        json!({"type":"object","required":["from","to"],"properties":{"from":point,"to":point}});
    let label =
        json!({"type":"object","required":["at","text"],"properties":{"at":point,"text":text}});
    let shape = json!({"type":"object","minProperties":1,"maxProperties":1,"additionalProperties":false,"properties":{
        "circle":circle,
        "box":box_shape,
        "arrow":arrow,
        "label":label
    }});
    let action = json!({
        "type":"object",
        "description":"Exactly one action key (for stopping or clearing overlays, use session_stop or overlay_annotate with shapes: []).",
        "minProperties":1,
        "maxProperties":1,
        "additionalProperties":false,
        "properties":{
            "text":{"type":"string","description":"Type literal text via Unicode injection; this is not a physical key press, so pages may see an empty KeyboardEvent.code. For a real key press (games, shortcut handlers), use key with a single-character chord instead."},
            "key":{"type":"object","description":"Press a real key chord, e.g. {\"chord\":[\"Down\"]} or {\"chord\":[\"s\"]} for a single printable character as a virtual-key press.","required":["chord"],"properties":{"chord":{"type":"array","items":text,"minItems":1}}},
            "click":{"type":"object","required":["target","button","count"],"properties":{"target":target,"button":{"type":"string","enum":["left","right","middle"]},"count":{"type":"integer","minimum":1,"maximum":255}}},
            "move":{"type":"object","required":["target"],"properties":{"target":target}},
            "drag":{"type":"object","required":["from","to"],"properties":{"from":target,"to":target}},
            "scroll":{"type":"object","required":["target","delta"],"properties":{"target":target,"delta":{"type":"integer"}}},
            "inspect":{"type":"object","properties":{"target":target}},
            "wait":{"type":"object","required":["secs","nanos"],"properties":{"secs":number,"nanos":number}},
            "circle":circle,
            "box":box_shape,
            "arrow":arrow,
            "label":label
        }
    });
    let update = json!({"type":"object","minProperties":1,"maxProperties":1,"additionalProperties":false,
        "properties":{"ready":action,"semantic_action":{"type":"object","required":["intent","target","expected_effect"],
            "properties":{"intent":{"type":"string","description":"Use open_url, launch_app, focus_window or clipboard_paste for native operations."},"target":text,"expected_effect":text}}}});
    let empty = json!({"type":"object","properties":{},"additionalProperties":false});
    json!([
        {"name":"desktop_observe","description":"Capture a PNG and source display geometry without the HUD.","inputSchema":{
            "type":"object","additionalProperties":false,"properties":{"monitor_id":{"type":"string","minLength":1},"max_size":{"type":"array","items":{"type":"integer","minimum":1},"minItems":2,"maxItems":2}}}},
        {"name":"desktop_act","description":"Submit one action or semantic update (provide either action or update, not both). Pass the observed envelope to fence stale actions. Destructive actions require local confirmation.","inputSchema":{
            "type":"object","properties":{"envelope":envelope,"action":action,"update":update},"additionalProperties":false}},
        {"name":"overlay_annotate","description":"Append shapes on the captured desktop. An empty list clears the canvas.","inputSchema":{
            "type":"object","properties":{"envelope":envelope,"base_revision":number,"shapes":{"type":"array","items":shape}},"required":["shapes"],"additionalProperties":false}},
        {"name":"session_status","description":"Read the current session state and revision counters.","inputSchema":empty},
        {"name":"session_resume","description":"Explicitly resume a paused or stopped session.","inputSchema":empty},
        {"name":"session_stop","description":"Stop automation, release held input and flush audio.","inputSchema":empty}
    ])
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Act {
    envelope: Option<Envelope>,
    action: Option<Action>,
    update: Option<Update>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Annotate {
    envelope: Option<Envelope>,
    base_revision: Option<u64>,
    shapes: Vec<OverlayShape>,
}

fn params<T: DeserializeOwned>(value: Value) -> Result<T, Value> {
    serde_json::from_value(value).map_err(|err| error(-32602, err.to_string()))
}

fn capture_params(args: Value) -> Result<CaptureRequest, Value> {
    // CaptureRequest permits missing fields. An unrecognized monitor selector
    // must not silently widen the capture to the whole desktop.
    if args.as_object().is_none_or(|fields| {
        fields
            .keys()
            .any(|key| !matches!(key.as_str(), "monitor_id" | "max_size"))
    }) {
        return Err(error(-32602, "Expected monitor_id or max_size"));
    }
    let request: CaptureRequest = params(args)?;
    if request
        .monitor_id
        .as_ref()
        .is_some_and(|id| id.trim().is_empty())
        || matches!(request.max_size, Some((0, _) | (_, 0)))
    {
        return Err(error(-32602, "Invalid capture region or size"));
    }
    Ok(request)
}

fn blocked(state: SessionState) -> Value {
    let state = json!(state);
    let message = ERR_MCP_BLOCKED.replacen("{}", state.as_str().unwrap(), 1);
    json!({"code":-32001,"message":message,"data":{"state":state}})
}

fn control_error(err: ControlError) -> Value {
    match err {
        ControlError::Blocked(state) => blocked(state),
        ControlError::InvalidRequest(reason) => error(-32602, reason),
        _ => error(-32000, err.to_string()),
    }
}

fn tool_result(data: Value, failed: bool) -> Value {
    json!({
        "content":[{"type":"text","text":data.to_string()}],
        "structuredContent":data,
        "isError":failed,
    })
}

fn envelope(status: &ControlStatus) -> Envelope {
    Envelope {
        session_id: status.session_id.clone(),
        generation_id: status.generation_id,
        scene_revision: status.scene_revision,
        command_id: format!("mcp-{}", status.next_seq),
        seq: status.next_seq,
        observation_id: status.observation_id,
    }
}

async fn call(control: &ControlHandle, id: &Value, request: Value) -> Result<Encoded, Value> {
    let name = request["name"]
        .as_str()
        .ok_or_else(|| error(-32602, "Expected a tool name"))?;
    let args = request
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));
    if !args.is_object() {
        return Err(error(-32602, "Expected an arguments object"));
    }
    match name {
        "session_status" | "session_stop" | "session_resume" => {
            if args != json!({}) {
                return Err(error(-32602, "This tool takes no arguments"));
            }
            if name == "session_stop" {
                control.stop().await.map_err(control_error)?;
            }
            if name == "session_resume" {
                control.resume().await.map_err(control_error)?;
            }
            let status = control.status().await.map_err(control_error)?;
            return Ok(Encoded::Json(tool_result(json!(status), false)));
        }
        "desktop_observe" | "desktop_act" | "overlay_annotate" => {}
        _ => return Err(error(-32602, "Unknown tool")),
    }

    let status = control.status().await.map_err(control_error)?;
    if control::blocked(status.state) {
        return Err(blocked(status.state));
    }
    let (header, update) = match name {
        "desktop_observe" => {
            let capture = capture_params(args)?;
            let observation = control.observe(capture).await.map_err(control_error)?;
            return screenshot(id, envelope(&status), observation)
                .await
                .map(Encoded::Raw);
        }
        "desktop_act" => {
            let act: Act = params(args)?;
            let update = match (act.action, act.update) {
                (Some(action), None) => Update::Ready(action),
                (None, Some(update @ (Update::Ready(_) | Update::SemanticAction { .. }))) => update,
                _ => return Err(error(-32602, "Provide one action or semantic update")),
            };
            (act.envelope.unwrap_or_else(|| envelope(&status)), update)
        }
        _ => {
            let annotation: Annotate = params(args)?;
            let header = annotation.envelope.unwrap_or_else(|| envelope(&status));
            let base_revision = annotation.base_revision.unwrap_or(header.scene_revision);
            (
                header,
                Update::SceneDelta {
                    base_revision,
                    changes: annotation.shapes,
                },
            )
        }
    };
    let outcome = control
        .submit(header, update)
        .await
        .map_err(control_error)?;
    let data = match outcome {
        ResultMsg::Executed { receipt, timings } => json!({
            "status":"executed", "observation_id":receipt.observation_id,
            "timings":{"queued":timings.queued,"grounding":timings.grounding,"execution":timings.execution}
        }),
        ResultMsg::Verified(evidence) => json!({
            "status":"verified","observation_id":evidence.observation_id,
            "verdict":evidence.verdict,"elapsed":evidence.elapsed
        }),
        ResultMsg::Failed(reason) => {
            return Ok(Encoded::Json(tool_result(
                json!({"status":"failed","reason":reason}),
                true,
            )));
        }
        ResultMsg::Nack {
            reason,
            current_generation,
            current_revision,
        } => {
            let status = control.status().await.map_err(control_error)?;
            if let Some(review_id) = status.review_id {
                return Ok(Encoded::Json(tool_result(
                    json!({"status":"reviewing","review_id":review_id,"reason":reason}),
                    false,
                )));
            }
            if control::blocked(status.state) {
                return Err(blocked(status.state));
            }
            return Ok(Encoded::Json(tool_result(
                json!({
                    "status":"nack","reason":reason,"current_generation":current_generation,"current_revision":current_revision
                }),
                true,
            )));
        }
    };
    Ok(Encoded::Json(tool_result(data, false)))
}

async fn screenshot(
    id: &Value,
    mut header: Envelope,
    observation: Observation,
) -> Result<Vec<u8>, Value> {
    let frame = observation.frame;
    let (width, height) = frame.dimensions();
    header.observation_id = Some(observation.observation_id);
    // Omit structuredContent on image-bearing responses: clients such as Codex
    // CLI serialize structuredContent alone and drop the sibling image block.
    let meta = json!({
        "observation_id": observation.observation_id,
        "envelope": header,
        "bounds": observation.bounds,
        "monitors": observation.monitors,
        "active_window": observation.active_window,
        "pointer": observation.pointer,
        "width": width,
        "height": height,
    })
    .to_string();
    let id = id.clone();
    tokio::task::spawn_blocking(move || {
        let png = crate::models::motor::vision::encode_png(&frame)?;
        let b64_len = png.len().div_ceil(3) * 4;
        let mut out = Vec::with_capacity(meta.len() + b64_len + 256);
        out.extend_from_slice(br#"{"jsonrpc":"2.0","id":"#);
        let _ = serde_json::to_writer(&mut out, &id);
        out.extend_from_slice(br#","result":{"content":[{"type":"text","text":"#);
        let _ = serde_json::to_writer(&mut out, &meta);
        out.extend_from_slice(br#"},{"type":"image","mimeType":"image/png","data":""#);
        let start = out.len();
        out.resize(start + b64_len, 0);
        let written = STANDARD
            .encode_slice(&png, &mut out[start..])
            .expect("base64 buffer sized for PNG");
        out.truncate(start + written);
        out.extend_from_slice(b"\"}],\"isError\":false}}\n");
        Ok::<_, image::ImageError>(out)
    })
    .await
    .map_err(|_| error(-32603, "Image encoder unavailable"))?
    .map_err(|err| error(-32603, err.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contains_key(value: &Value, needle: &str) -> bool {
        match value {
            Value::Object(map) => {
                map.contains_key(needle) || map.values().any(|entry| contains_key(entry, needle))
            }
            Value::Array(items) => items.iter().any(|entry| contains_key(entry, needle)),
            _ => false,
        }
    }

    #[test]
    fn tool_schemas_avoid_one_of_and_keep_action_wire_compatibility() {
        let list = tools();
        assert!(!contains_key(&list, "oneOf"));
        let act = list
            .as_array()
            .unwrap()
            .iter()
            .find(|tool| tool["name"] == "desktop_act")
            .unwrap();
        let action = &act["inputSchema"]["properties"]["action"];
        assert_eq!(action["type"], "object");
        let props = action["properties"].as_object().unwrap();
        for key in [
            "text", "key", "click", "move", "drag", "scroll", "inspect", "wait", "circle", "box",
            "arrow", "label",
        ] {
            assert!(props.contains_key(key), "missing action schema key {key}");
        }
        assert_eq!(props["click"]["properties"]["button"]["type"], "string");
        assert!(
            params::<Act>(json!({
                "action": {
                    "click": {
                        "target": {"point": {"x": 0.5, "y": 0.5}},
                        "button": "left",
                        "count": 1
                    }
                }
            }))
            .is_ok()
        );
        assert!(
            params::<Act>(json!({
                "action": {
                    "circle": {"center": {"x": 0.25, "y": 0.25}, "radius_px": 10.0}
                }
            }))
            .is_ok()
        );
        assert!(params::<Act>(json!({"action": "stop"})).is_ok());
        assert!(params::<Act>(json!({"action": "clear"})).is_ok());
    }

    #[test]
    fn capture_arguments_preserve_monitor_and_resolution() {
        let capture = capture_params(json!({"monitor_id":"right", "max_size":[640, 360]})).unwrap();
        assert_eq!(capture.monitor_id.as_deref(), Some("right"));
        assert_eq!(capture.max_size, Some((640, 360)));
    }

    #[test]
    fn semantic_update_accepts_the_frozen_wire_format_and_rejects_a_remote_confirmation() {
        let update = json!({"semantic_action":{
            "intent":"focus_window", "target":"Notes", "expected_effect":"Notes has focus"
        }});
        let args: Act = params(json!({"update":update})).unwrap();
        assert!(
            matches!(args.update, Some(Update::SemanticAction { target, .. }) if target == "Notes")
        );
        assert!(params::<Act>(json!({"update":update, "confirm":true})).is_err());
    }
}
