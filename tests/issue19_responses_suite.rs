use std::{sync::Arc, time::Duration};

use base64::{Engine, engine::general_purpose::STANDARD};
use deskdive::{
    control::{Action, Envelope, ResultMsg, Update},
    desktop::{Observation, Rect},
    models::{
        Brain, BrainEvent, BrainInput, Ctx, Input, ModelError, ProfileConfig, SpeechEvent, brain,
        routing::{RoutingConfig, build_models},
        speech,
    },
};
use futures::{SinkExt, StreamExt, TryStreamExt, stream};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::{TcpListener, TcpStream},
    time::Instant,
};
use tokio_tungstenite::{accept_async, tungstenite::Message};

fn context() -> Ctx {
    Ctx {
        session_id: "desk".into(),
        generation_id: 7,
        deadline: Instant::now() + Duration::from_secs(5),
        cancellation_token: Default::default(),
    }
}

fn frame(id: u64, width: u32, height: u32) -> BrainInput {
    BrainInput::Observation {
        observation: Observation {
            observation_id: id,
            captured_at: Instant::now(),
            bounds: Rect {
                x: 0,
                y: 0,
                width,
                height,
            },
            frame: Arc::new(image::RgbaImage::new(width, height)),
            monitors: vec![],
            active_window: None,
            pointer: None,
        },
        scene_revision: id + 10,
    }
}

fn assert_frame(part: &Value, size: (u32, u32)) {
    assert_eq!(part["type"], "input_image");
    let url = part["image_url"].as_str().unwrap();
    let bytes = STANDARD
        .decode(url.strip_prefix("data:image/jpeg;base64,").unwrap())
        .unwrap();
    let image = image::load_from_memory_with_format(&bytes, image::ImageFormat::Jpeg).unwrap();
    assert_eq!((image.width(), image.height()), size);
}

async fn bind() -> TcpListener {
    TcpListener::bind("127.0.0.1:0").await.unwrap()
}

fn profile(listener: &TcpListener) -> ProfileConfig {
    ProfileConfig {
        adapter: "openai-responses".into(),
        model: Some("fixture".into()),
        endpoint: Some(format!("http://{}/v1/", listener.local_addr().unwrap())),
        api_key_env: None,
        thinking: None,
        reasoning_effort: None,
        voice: None,
    }
}

async fn request(listener: &TcpListener) -> (TcpStream, String, Vec<u8>) {
    let mut stream = BufReader::new(listener.accept().await.unwrap().0);
    let mut head = String::new();
    while !head.ends_with("\r\n\r\n") {
        assert_ne!(stream.read_line(&mut head).await.unwrap(), 0);
    }
    let len = head
        .lines()
        .find_map(|line| line.strip_prefix("content-length: "))
        .unwrap();
    let mut body = vec![0; len.parse().unwrap()];
    stream.read_exact(&mut body).await.unwrap();
    (stream.into_inner(), head, body)
}

async fn responses_request(listener: &TcpListener) -> (TcpStream, Value) {
    let (socket, head, body) = request(listener).await;
    assert!(head.starts_with("POST /v1/responses HTTP/1.1"));
    assert!(!head.to_ascii_lowercase().contains("authorization:"));
    (socket, serde_json::from_slice(&body).unwrap())
}

async fn respond(mut socket: TcpStream, status: &str, mime: &str, data: &str) {
    let response = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {mime}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{data}",
        data.len()
    );
    socket.write_all(response.as_bytes()).await.unwrap();
}

async fn sse(socket: TcpStream, records: &[Value]) {
    let data: String = records.iter().map(|v| format!("data: {v}\n\n")).collect();
    respond(socket, "200 OK", "text/event-stream", &data).await;
}

fn call(index: u64, id: &str, name: &str) -> Value {
    json!({"type":"response.output_item.added","output_index":index,
        "item":{"type":"function_call","id":format!("fc_{id}"),"call_id":id,"name":name,"arguments":""}})
}

fn result(id: &str) -> BrainInput {
    BrainInput::ToolResult {
        command_id: id.into(),
        result: ResultMsg::Failed("try again".into()),
    }
}

fn action(id: &str, seq: u64, frame: u64, action: Action) -> BrainEvent {
    BrainEvent::Update {
        envelope: Envelope {
            session_id: "desk".into(),
            generation_id: 7,
            seq,
            command_id: id.into(),
            observation_id: Some(frame),
            scene_revision: frame + 10,
        },
        update: Update::Ready(action),
    }
}

async fn run(model: &dyn Brain, input: Vec<BrainInput>) -> Vec<BrainEvent> {
    model
        .open(context(), stream::iter(input).boxed())
        .try_collect()
        .await
        .unwrap()
}

fn prompt(text: &str) -> Input<BrainInput> {
    stream::iter([BrainInput::Text(text.into())]).boxed()
}

#[tokio::test]
async fn http_errors_include_only_filtered_codes_or_types_after_the_status() {
    let listener = bind().await;
    let mut config = profile(&listener);
    config.adapter = "openai-compat".into();
    let model = brain::build(&config, Some("private-token")).unwrap();
    for (body, expected) in [
        ("", "HTTP 404"),
        ("private-token", "HTTP 404"),
        (
            r#"{"error":{"code":"unsupported_endpoint","message":"Bearer private-token"}}"#,
            "HTTP 404 (unsupported_endpoint)",
        ),
        (
            r#"{"error":{"type":"invalid_request_error","message":"Endpoint not supported."}}"#,
            "HTTP 404 (invalid_request_error)",
        ),
        (r#"{"error":{"code":"private-token"}}"#, "HTTP 404"),
        (r#"{"error":{"code":"private_token"}}"#, "HTTP 404"),
        (r#"{"error":{"code":"missing-route"}}"#, "HTTP 404"),
        (
            r#"{"error":{"code":"rate_limit_exceeded"}}"#,
            "HTTP 404 (rate_limit_exceeded)",
        ),
        (
            r#"{"error":{"code":"model_not_found"}}"#,
            "HTTP 404 (model_not_found)",
        ),
        (
            r#"{"error":{"code":"INVALID_ARGUMENT"}}"#,
            "HTTP 404 (INVALID_ARGUMENT)",
        ),
        (
            r#"{"error":{"code":"bad.ToKeN","type":"route.v2"}}"#,
            "HTTP 404 (route.v2)",
        ),
        (r#"{"error":{"code":"_bad","type":"1bad"}}"#, "HTTP 404"),
        (
            r#"{"error":{"code":"bad/route","type":"bad route"}}"#,
            "HTTP 404",
        ),
        (
            r#"{"error":{"code":"abcdef0123456789","type":"SK_value"}}"#,
            "HTTP 404",
        ),
        (
            r#"{"error":{"code":"api_KEY","type":"SeCrEt"}}"#,
            "HTTP 404",
        ),
        (
            r#"{"error":{"code":"beARer","type":"PaSSword"}}"#,
            "HTTP 404",
        ),
        (
            r#"{"error":{"code":"Credentials","type":"oauth"}}"#,
            "HTTP 404",
        ),
        (
            &format!(r#"{{"error":{{"code":"{}"}}}}"#, "x".repeat(49)),
            "HTTP 404",
        ),
        (
            r#"{"error":{"code":"SK-private","type":"missing_route","message":"https://test/?token=hidden"}}"#,
            "HTTP 404 (missing_route)",
        ),
        (
            r#"{"error":{"code":"Bearer hidden","type":"bad\ninput","message":"private\r\ndetail"}}"#,
            "HTTP 404",
        ),
        (
            r#"{"error":{"code":"bad?api_key=hidden","type":"sk-secret","message":"bEaReR hidden"}}"#,
            "HTTP 404",
        ),
        (
            r#"{"error":{"reason":"private-token","message":"AuthBearer hidden"}}"#,
            "HTTP 404",
        ),
        (
            &format!(
                r#"{{"padding":"{}","error":{{"code":"too_late"}}}}"#,
                "x".repeat(4096)
            ),
            "HTTP 404",
        ),
    ] {
        let server = async {
            let (socket, _, _) = request(&listener).await;
            respond(socket, "404 Not Found", "application/json", body).await;
        };
        let mut events = model.open(context(), prompt("hi"));
        let ((), error) = tokio::join!(server, events.try_next());
        let ModelError::Transport(message) = error.unwrap_err() else {
            panic!()
        };
        assert_eq!(message, expected);
    }
}

#[tokio::test]
async fn transcription_still_retries_when_the_stream_rejection_contains_json() {
    let listener = bind().await;
    let mut config = profile(&listener);
    config.adapter = "openai-stt".into();
    let model = speech::build(&config, None).unwrap();
    let server = tokio::spawn(async move {
        let (socket, _, _) = request(&listener).await;
        respond(
            socket,
            "422 Unprocessable Content",
            "application/json",
            r#"{"error":{"code":"unsupported_stream"}}"#,
        )
        .await;
        let (socket, _, body) = request(&listener).await;
        assert!(!String::from_utf8_lossy(&body).contains("name=\"stream\""));
        respond(socket, "200 OK", "application/json", r#"{"text":"heard"}"#).await;
    });
    let events = model
        .open(context(), stream::iter([vec![1000]]).boxed())
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(
        events,
        [
            SpeechEvent::SpeechStarted,
            SpeechEvent::Final("heard".into()),
            SpeechEvent::SpeechEnded
        ]
    );
    server.await.unwrap();
}

#[tokio::test]
async fn failed_or_incomplete_streams_never_publish_buffered_calls_or_private_details() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener), None).unwrap();
    for (last, expected) in [
        (
            json!({"type":"response.failed","response":{"error":{"code":"server_error",
            "message":"Bearer private-token"}}}),
            "Response failed (server_error)",
        ),
        (
            json!({"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"}}}),
            "Response incomplete",
        ),
        (
            json!({"type":"response.incomplete","response":{"incomplete_details":{"reason":"private_detail"}}}),
            "Response incomplete",
        ),
        (
            json!({"type":"error","code":"unsupported_endpoint","message":"sk-private"}),
            "Provider reported an error (unsupported_endpoint)",
        ),
        (
            json!({"error":{"type":"overloaded","message":"https://api.test/?key=private"}}),
            "Provider reported an error (overloaded)",
        ),
        (
            json!({"type":"error","error":{"code":"sk-private","type":"Bearer secret"}}),
            "Provider reported an error",
        ),
        (
            json!({"type":"error","code":"private_token","message":"Endpoint not supported."}),
            "Provider reported an error",
        ),
    ] {
        let server = async {
            let (socket, _) = responses_request(&listener).await;
            sse(socket, &[
                call(0, "never", "stop"),
                json!({"type":"response.function_call_arguments.delta","item_id":"fc_never","delta":"{}"}),
                last,
            ]).await;
        };
        let mut events = model.open(context(), prompt("go"));
        let ((), error) = tokio::join!(server, events.try_next());
        let ModelError::Protocol(message) = error.unwrap_err() else {
            panic!()
        };
        assert_eq!(message, expected);
        assert!(events.next().await.is_none());
    }
}

#[tokio::test]
async fn malformed_batches_and_missing_completion_do_not_commit_any_actions_or_history() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener), None).unwrap();
    let first = call(0, "a", "inspect");
    let args =
        json!({"type":"response.function_call_arguments.done","item_id":"fc_a","arguments":"{}"});
    let second = call(1, "b", "stop");
    let complete = json!({"type":"response.completed"});
    for tail in [
        String::new(),
        "data: [DONE]\n\n".into(),
        format!(
            "data: {second}\n\ndata: {}\n\ndata: {}\n\ndata: {complete}\n\n",
            json!({"type":"response.function_call_arguments.delta","item_id":"fc_b","delta":"{"}),
            json!({"type":"response.function_call_arguments.done","item_id":"fc_b","arguments":"{}"})
        ),
        format!(
            "data: {second}\n\ndata: {}\n\ndata: {complete}\n\n",
            json!({"type":"response.output_item.done","output_index":1,
                "item":{"type":"function_call","id":"fc_b","call_id":"wrong","name":"stop","arguments":"{}"}})
        ),
    ] {
        let server = async {
            let (socket, body) = responses_request(&listener).await;
            assert_eq!(body["input"].as_array().unwrap().len(), 1);
            let data = format!("data: {first}\n\ndata: {args}\n\n{tail}");
            respond(socket, "200 OK", "text/event-stream", &data).await;
        };
        let mut events = model.open(context(), prompt("inspect"));
        let ((), first) = tokio::join!(server, events.try_next());
        assert!(matches!(first, Err(ModelError::Protocol(_))));
    }
}

#[tokio::test]
async fn contradictory_tool_records_reject_the_whole_turn() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener), None).unwrap();
    for last in [
        json!({"type":"response.function_call_arguments.done","item_id":"fc_b",
            "output_index":0,"arguments":r#"{"text":"go"}"#}),
        json!({"type":"response.function_call_arguments.done","item_id":"fc_b",
            "output_index":1,"arguments":r#"{"text":"stop"}"#}),
        json!({"type":"response.output_item.done","output_index":1,
            "item":{"type":"function_call","id":"fc_b","call_id":"b","name":"text",
                "arguments":r#"{"text":"stop"}"#}}),
    ] {
        let server = async {
            let (socket, body) = responses_request(&listener).await;
            assert_eq!(body["input"].as_array().unwrap().len(), 1);
            sse(socket, &[
                call(0, "a", "inspect"),
                json!({"type":"response.function_call_arguments.done","output_index":0,"arguments":"{}"}),
                call(1, "b", "text"),
                json!({"type":"response.function_call_arguments.delta","item_id":"fc_b",
                    "output_index":1,"delta":r#"{"text":"go"}"#}),
                last.clone(),
                json!({"type":"response.completed"}),
            ]).await;
        };
        let mut events = model.open(context(), prompt("go"));
        let ((), first) = tokio::join!(server, events.try_next());
        assert!(
            matches!(&first, Err(ModelError::Protocol(message)) if message == "Malformed model event"),
            "received {first:?} for {last}"
        );
        assert!(events.next().await.is_none());
    }
}

#[tokio::test]
async fn websocket_errors_include_only_the_sanitized_provider_code() {
    let listener = bind().await;
    let mut config = profile(&listener);
    config.adapter = "gemini-live".into();
    config.endpoint = Some(format!("ws://{}", listener.local_addr().unwrap()));
    let model = brain::build(&config, Some("test")).unwrap();
    let server = async {
        let mut ws = accept_async(listener.accept().await.unwrap().0)
            .await
            .unwrap();
        ws.next().await.unwrap().unwrap();
        ws.send(Message::text(
            r#"{"error":{"code":429,"message":"Bearer private"}}"#,
        ))
        .await
        .unwrap();
    };
    let mut events = model.open(context(), prompt("test"));
    let ((), error) = tokio::join!(server, events.try_next());
    let ModelError::Protocol(message) = error.unwrap_err() else {
        panic!()
    };
    assert_eq!(message, "Provider rejected the request (429)");
}

#[tokio::test]
async fn takeover_keeps_completed_history_and_discards_unanswered_calls() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener), None).unwrap();
    let server = tokio::spawn(async move {
        let (socket, _) = responses_request(&listener).await;
        sse(
            socket,
            &[
                json!({"type":"response.output_text.delta","delta":"saved"}),
                json!({"type":"response.completed"}),
            ],
        )
        .await;
        let (socket, _) = responses_request(&listener).await;
        sse(socket, &[
            call(0, "old", "inspect"),
            json!({"type":"response.function_call_arguments.done","output_index":0,"arguments":"{}"}),
            json!({"type":"response.completed"}),
        ]).await;
        let (socket, other) = responses_request(&listener).await;
        assert_eq!(other["input"].as_array().unwrap().len(), 1);
        sse(socket, &[json!({"type":"response.completed"})]).await;
        let (socket, next) = responses_request(&listener).await;
        assert_eq!(next["input"].as_array().unwrap().len(), 3);
        assert_eq!(next["input"][1]["content"], "saved");
        assert_eq!(next["input"][2]["content"][0]["text"], "resume");
        sse(socket, &[json!({"type":"response.completed"})]).await;
    });
    run(
        &*model,
        vec![
            BrainInput::Text("first".into()),
            frame(1, 4, 4),
            BrainInput::Text("pending".into()),
        ],
    )
    .await;
    for input in [prompt("too early"), stream::iter([result("wrong")]).boxed()] {
        assert!(matches!(
            model.open(context(), input).try_next().await,
            Err(ModelError::Protocol(_))
        ));
    }
    let other = Ctx {
        session_id: "other".into(),
        ..context()
    };
    let next = Ctx {
        generation_id: 8,
        ..context()
    };
    for ctx in [other, next] {
        assert_eq!(
            model.open(ctx, prompt("resume")).try_next().await.unwrap(),
            Some(BrainEvent::Finished)
        );
    }
    let mut stale = model.open(context(), stream::iter([result("old")]).boxed());
    assert!(matches!(stale.try_next().await, Err(ModelError::Cancelled)));
    server.await.unwrap();
}

#[tokio::test]
async fn cancellation_and_deadline_drop_the_request_without_saving_it() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener), None).unwrap();
    let expired = Ctx {
        deadline: Instant::now() - Duration::from_secs(1),
        ..context()
    };
    assert!(matches!(
        model.open(expired, prompt("late")).try_next().await,
        Err(ModelError::DeadlineExceeded)
    ));
    let ctx = context();
    let cancel = ctx.cancellation_token.clone();
    let server = tokio::spawn(async move {
        let (_stalled, body) = responses_request(&listener).await;
        assert_eq!(body["input"][0]["content"][0]["text"], "stall");
        cancel.cancel();
        let (socket, retry) = responses_request(&listener).await;
        assert_eq!(retry["input"].as_array().unwrap().len(), 1);
        assert_eq!(retry["input"][0]["content"][0]["text"], "retry");
        sse(socket, &[json!({"type":"response.completed"})]).await;
    });
    let mut stalled = model.open(ctx, prompt("stall"));
    assert!(matches!(
        stalled.try_next().await,
        Err(ModelError::Cancelled)
    ));
    assert_eq!(
        model
            .open(context(), prompt("retry"))
            .try_next()
            .await
            .unwrap(),
        Some(BrainEvent::Finished)
    );
    server.await.unwrap();
}

#[tokio::test]
async fn tool_calls_are_ordered_reconciled_once_and_followed_by_the_latest_screen() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener), None).unwrap();
    let server = tokio::spawn(async move {
        let (socket, _) = responses_request(&listener).await;
        let reasoning = json!({"type":"reasoning","id":"rs_1","summary":[]});
        let message = json!({"type":"message","id":"msg_1","role":"assistant","status":"completed",
            "content":[{"type":"output_text","text":"working","annotations":[],"logprobs":[]}]});
        sse(socket, &[
            json!({"type":"response.output_item.done","output_index":0,"item":reasoning}),
            json!({"type":"response.output_text.delta","output_index":1,"delta":"working"}),
            json!({"type":"response.output_item.done","output_index":1,"item":message}),
            call(3, "b", "text"),
            call(2, "a", "inspect"),
            json!({"type":"response.function_call_arguments.delta","item_id":"fc_b","delta":"{\"text\":"}),
            json!({"type":"response.function_call_arguments.done","item_id":"fc_a","arguments":"{}"}),
            json!({"type":"response.function_call_arguments.delta","output_index":3,"delta":"\"go\"}"}),
            json!({"type":"response.function_call_arguments.done","item_id":"fc_b","arguments":r#"{ "text": "go" }"#}),
            json!({"type":"response.output_item.done","output_index":3,
                "item":{"type":"function_call","id":"fc_b","call_id":"b","name":"text","arguments":"{\"text\":\"go\"}"}}),
            json!({"type":"response.completed"}),
        ]).await;
        let (socket, next) = responses_request(&listener).await;
        let input = next["input"].as_array().unwrap();
        assert_eq!(input.len(), 8);
        assert_eq!(input[1], reasoning);
        assert_eq!(input[2], message);
        assert_eq!(
            input[3],
            json!({"type":"function_call","call_id":"a","name":"inspect","arguments":"{}"})
        );
        assert_eq!(
            input[4],
            json!({"type":"function_call","call_id":"b","name":"text","arguments":"{\"text\":\"go\"}"})
        );
        for (item, id) in input[5..7].iter().zip(["a", "b"]) {
            assert_eq!(item["type"], "function_call_output");
            assert_eq!(item["call_id"], id);
            assert_eq!(
                serde_json::from_str::<Value>(item["output"].as_str().unwrap()).unwrap(),
                json!({"status":"failed","reason":"try again"})
            );
        }
        assert_eq!(input[7]["role"], "user");
        assert_frame(&input[7]["content"][0], (20, 10));
        sse(socket, &[
            call(0, "c", "wait"),
            json!({"type":"response.output_item.done","output_index":0,
                "item":{"type":"function_call","id":"fc_c","call_id":"c","name":"wait","arguments":"{\"ms\":10}"}}),
            json!({"type":"response.completed"}),
        ]).await;
        let (socket, last) = responses_request(&listener).await;
        assert_eq!(last["input"][9]["call_id"], "c");
        sse(socket, &[json!({"type":"response.completed"})]).await;
    });
    assert_eq!(
        run(
            &*model,
            vec![frame(41, 8, 4), BrainInput::Text("go".into())]
        )
        .await,
        [
            BrainEvent::TextDelta("working".into()),
            action("a", 1, 41, Action::Inspect { target: None }),
            action("b", 2, 41, Action::Text("go".into())),
        ]
    );
    let next = run(
        &*model,
        vec![
            result("a"),
            frame(42, 12, 6),
            result("b"),
            frame(43, 20, 10),
            result("c"),
        ],
    )
    .await;
    assert_eq!(
        next,
        [
            action("c", 3, 43, Action::Wait(Duration::from_millis(10))),
            BrainEvent::Finished,
        ]
    );
    server.await.unwrap();
}

#[tokio::test]
async fn refusals_are_emitted_and_replayed_once_with_or_without_deltas() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener), None).unwrap();
    let server = async {
        let (socket, _) = responses_request(&listener).await;
        sse(
            socket,
            &[
                json!({"type":"response.refusal.delta","delta":"I can"}),
                json!({"type":"response.refusal.delta","delta":"not."}),
                json!({"type":"response.refusal.done","refusal":"I cannot."}),
                json!({"type":"response.completed"}),
            ],
        )
        .await;
        let (socket, second) = responses_request(&listener).await;
        sse(
            socket,
            &[
                json!({"type":"response.refusal.done","refusal":"No."}),
                json!({"type":"response.completed"}),
            ],
        )
        .await;
        let (socket, third) = responses_request(&listener).await;
        sse(socket, &[json!({"type":"response.completed"})]).await;
        (second, third)
    };
    let input = ["first", "second", "third"]
        .into_iter()
        .map(|text| BrainInput::Text(text.into()))
        .collect();
    let ((second, third), events) = tokio::join!(server, run(&*model, input));
    assert_eq!(
        events,
        [
            BrainEvent::TextDelta("I can".into()),
            BrainEvent::TextDelta("not.".into()),
            BrainEvent::Finished,
            BrainEvent::TextDelta("No.".into()),
            BrainEvent::Finished,
            BrainEvent::Finished,
        ]
    );
    assert_eq!(second["input"][1]["content"], "I cannot.");
    assert_eq!(third["input"][3]["content"], "No.");
}

#[tokio::test]
async fn local_responses_streams_visible_text_and_replays_the_accepted_screen_and_answer() {
    let listener = bind().await;
    let mut config = RoutingConfig::default();
    config.routing.brain = "local".into();
    let mut local = profile(&listener);
    local.reasoning_effort = Some("high".into());
    config.profiles.insert("local".into(), local);
    let brain = build_models(&config).unwrap().brain;
    let (release, wait) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(async move {
        let (mut socket, body) = responses_request(&listener).await;
        assert_eq!(body["model"], "fixture");
        assert_eq!(body["stream"], true);
        assert!(body["instructions"].as_str().unwrap().contains("DeskDive"));
        assert_eq!(body["reasoning"], json!({"effort":"high"}));
        assert!(body.get("messages").is_none() && body.get("reasoning_effort").is_none());
        let tools = body["tools"].as_array().unwrap();
        assert!(tools.iter().any(|tool| tool["name"] == "semantic_action"));
        assert!(tools.iter().all(|tool| tool["type"] == "function"
            && tool.get("function").is_none()
            && tool["name"].is_string()
            && tool["description"].is_string()
            && tool["parameters"]["type"] == "object"
            && tool["strict"] == false));
        let input = &body["input"][0];
        assert_eq!(input["type"], "message");
        assert_eq!(input["role"], "user");
        assert_eq!(
            input["content"][0],
            json!({"type":"input_text","text":"Where?"})
        );
        assert_frame(&input["content"][1], (512, 256));

        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
            )
            .await
            .unwrap();
        socket
            .write_all(
                r#"event: response.reasoning_summary_text.delta
data: {"type":"response.reasoning_summary_text.delta","delta":"private summary"}

data: {"type":"response.reasoning_text.delta","delta":"private reasoning"}

data: {"type":"response.output_text.delta","delta":"Up"}

"#
                .as_bytes(),
            )
            .await
            .unwrap();
        wait.await.unwrap();
        socket
            .write_all(
                r#"data: {"type":"response.output_text.delta","delta":" ↑"}

data: {"type":"response.completed"}

"#
                .as_bytes(),
            )
            .await
            .unwrap();
        drop(socket);
        let (socket, next) = responses_request(&listener).await;
        assert_eq!(next["instructions"], body["instructions"]);
        assert_eq!(
            next["input"],
            json!([
                input,
                {"type":"message","role":"assistant","content":"Up ↑"},
                {"type":"message","role":"user","content":[{"type":"input_text","text":"Again"}]}
            ])
        );
        sse(socket, &[json!({"type":"response.completed"})]).await;
    });
    let input = stream::iter([BrainInput::Text("Where?".into()), frame(4, 1024, 512)]).boxed();
    let mut out = brain.open(context(), input);
    assert_eq!(
        out.try_next().await.unwrap(),
        Some(BrainEvent::TextDelta("Up".into()))
    );
    release.send(()).unwrap();
    assert_eq!(
        out.try_collect::<Vec<_>>().await.unwrap(),
        [BrainEvent::TextDelta(" ↑".into()), BrainEvent::Finished]
    );
    let next = brain.open(
        context(),
        stream::iter([BrainInput::Text("Again".into())]).boxed(),
    );
    assert_eq!(
        next.try_collect::<Vec<_>>().await.unwrap(),
        [BrainEvent::Finished]
    );
    server.await.unwrap();
}

#[tokio::test]
async fn unknown_item_id_cannot_overwrite_an_already_bound_output_index() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener), None).unwrap();
    for bad in [
        json!({"type":"response.function_call_arguments.delta","item_id":"fc_other",
            "output_index":0,"delta":r#"{"text":"hijacked"}"#}),
        json!({"type":"response.function_call_arguments.done","item_id":"fc_other",
            "output_index":0,"arguments":"{}"}),
        json!({"type":"response.output_item.done","output_index":0,
            "item":{"type":"function_call","id":"fc_other","call_id":"a","name":"inspect","arguments":"{}"}}),
        json!({"type":"response.output_item.done","item_id":"fc_other","output_index":0,
            "item":{"type":"function_call","id":"fc_a","call_id":"a","name":"inspect","arguments":"{}"}}),
    ] {
        let server = async {
            let (socket, _) = responses_request(&listener).await;
            sse(
                socket,
                &[
                    call(0, "a", "inspect"),
                    bad.clone(),
                    json!({"type":"response.completed"}),
                ],
            )
            .await;
        };
        let mut events = model.open(context(), prompt("go"));
        let ((), first) = tokio::join!(server, events.try_next());
        assert!(
            matches!(&first, Err(ModelError::Protocol(message)) if message == "Malformed model event"),
            "received {first:?} for {bad}"
        );
    }
}

#[tokio::test]
async fn post_done_deltas_and_null_or_empty_done_arguments_are_rejected() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener), None).unwrap();
    let cases = [
        vec![
            call(0, "a", "text"),
            json!({"type":"response.function_call_arguments.delta","item_id":"fc_a","delta":r#"{"text":"hi"}"#}),
            json!({"type":"response.function_call_arguments.done","item_id":"fc_a","arguments":r#"{"text":"hi"}"#}),
            json!({"type":"response.function_call_arguments.delta","item_id":"fc_a","delta":"oops"}),
            json!({"type":"response.completed"}),
        ],
        vec![
            call(0, "a", "text"),
            json!({"type":"response.function_call_arguments.delta","item_id":"fc_a","delta":r#"{"text":"hi"}"#}),
            json!({"type":"response.function_call_arguments.done","item_id":"fc_a","arguments":""}),
            json!({"type":"response.completed"}),
        ],
        vec![
            call(0, "a", "text"),
            json!({"type":"response.function_call_arguments.done","item_id":"fc_a","arguments":Value::Null}),
            json!({"type":"response.completed"}),
        ],
        vec![
            json!({"type":"response.output_item.done","output_index":0,
                "item":{"type":"function_call","id":"fc_a","call_id":"a","name":"inspect","arguments":""}}),
            json!({"type":"response.completed"}),
        ],
    ];
    for records in cases {
        let server = async {
            let (socket, _) = responses_request(&listener).await;
            sse(socket, &records).await;
        };
        let mut events = model.open(context(), prompt("go"));
        let ((), first) = tokio::join!(server, events.try_next());
        assert!(
            matches!(&first, Err(ModelError::Protocol(message)) if message == "Malformed model event"),
            "received {first:?} for {records:?}"
        );
    }
}

#[tokio::test]
async fn interleaved_reasoning_messages_and_calls_replay_in_output_index_order() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener), None).unwrap();
    let reasoning = json!({"type":"reasoning","id":"rs_0","summary":[]});
    let msg1 = json!({"type":"message","id":"msg_1","role":"assistant","status":"completed",
        "content":[{"type":"output_text","text":"first"}]});
    let msg3 = json!({"type":"message","id":"msg_3","role":"assistant","status":"completed",
        "content":[{"type":"output_text","text":"second"}]});
    let server = tokio::spawn(async move {
        let (socket, _) = responses_request(&listener).await;
        sse(socket, &[
            json!({"type":"response.output_item.done","output_index":3,"item":msg3}),
            call(4, "b", "text"),
            json!({"type":"response.output_item.done","output_index":1,"item":msg1}),
            json!({"type":"response.output_item.done","output_index":0,"item":reasoning}),
            call(2, "a", "inspect"),
            json!({"type":"response.function_call_arguments.done","item_id":"fc_b","arguments":r#"{"text":"go"}"#}),
            json!({"type":"response.function_call_arguments.done","item_id":"fc_a","arguments":"{}"}),
            json!({"type":"response.completed"}),
        ]).await;
        let (socket, next) = responses_request(&listener).await;
        let input = next["input"].as_array().unwrap();
        assert_eq!(input[1], reasoning);
        assert_eq!(input[2], msg1);
        assert_eq!(input[3]["call_id"], "a");
        assert_eq!(input[4], msg3);
        assert_eq!(input[5]["call_id"], "b");
        sse(socket, &[json!({"type":"response.completed"})]).await;
    });
    assert_eq!(
        run(&*model, vec![frame(1, 8, 4), BrainInput::Text("go".into())]).await,
        [
            action("a", 1, 1, Action::Inspect { target: None }),
            action("b", 2, 1, Action::Text("go".into())),
        ]
    );
    assert_eq!(
        run(&*model, vec![result("a"), result("b")]).await,
        [BrainEvent::Finished]
    );
    server.await.unwrap();
}

#[tokio::test]
async fn delta_only_text_after_call_keeps_explicit_output_index_order() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener), None).unwrap();
    let server = tokio::spawn(async move {
        let (socket, _) = responses_request(&listener).await;
        sse(socket, &[
            call(0, "a", "inspect"),
            json!({"type":"response.function_call_arguments.done","item_id":"fc_a","arguments":"{}"}),
            json!({"type":"response.output_text.delta","output_index":1,"delta":"checking"}),
            json!({"type":"response.completed"}),
        ]).await;
        let (socket, next) = responses_request(&listener).await;
        let input = next["input"].as_array().unwrap();
        assert_eq!(input[1]["type"], "function_call");
        assert_eq!(input[1]["call_id"], "a");
        assert_eq!(input[2]["type"], "message");
        assert_eq!(input[2]["content"], "checking");
        sse(socket, &[json!({"type":"response.completed"})]).await;
    });
    assert_eq!(
        run(&*model, vec![frame(1, 8, 4), BrainInput::Text("go".into())]).await,
        [
            BrainEvent::TextDelta("checking".into()),
            action("a", 1, 1, Action::Inspect { target: None }),
        ]
    );
    assert_eq!(
        run(&*model, vec![result("a")]).await,
        [BrainEvent::Finished]
    );
    server.await.unwrap();
}

#[tokio::test]
async fn newer_screenshots_prune_stale_input_images_from_responses_history() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener), None).unwrap();
    let count_images = |body: &Value| {
        body["input"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|item| item["content"].as_array())
            .flatten()
            .filter(|part| part["type"] == "input_image")
            .count()
    };
    let server = tokio::spawn(async move {
        // Turn 1: initial screenshot + prompt.
        let (socket, first) = responses_request(&listener).await;
        assert_eq!(count_images(&first), 1);
        sse(socket, &[json!({"type":"response.completed"})]).await;

        // Turn 2: new screenshot arrives -> prior screenshot must be pruned.
        let (socket, second) = responses_request(&listener).await;
        assert_eq!(count_images(&second), 1);
        sse(socket, &[json!({"type":"response.completed"})]).await;

        // Turn 3: follow-up text without a new screenshot keeps turn 2's image.
        let (socket, third) = responses_request(&listener).await;
        assert_eq!(count_images(&third), 1);
        sse(socket, &[json!({"type":"response.completed"})]).await;
    });
    assert_eq!(
        run(
            &*model,
            vec![frame(1, 8, 4), BrainInput::Text("step 1".into())]
        )
        .await,
        [BrainEvent::Finished]
    );
    assert_eq!(
        run(
            &*model,
            vec![frame(2, 8, 4), BrainInput::Text("step 2".into())]
        )
        .await,
        [BrainEvent::Finished]
    );
    assert_eq!(
        run(&*model, vec![BrainInput::Text("step 3".into())]).await,
        [BrainEvent::Finished]
    );
    server.await.unwrap();
}
