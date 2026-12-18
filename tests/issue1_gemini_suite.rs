//! Exercise the Live wire protocol with the real adapter and a loopback server.
#[path = "control_support.rs"]
pub mod support;

use std::{sync::Arc, time::Duration};

use base64::{Engine, engine::general_purpose::STANDARD};
use deskdive::{
    control::{
        Action, ControlHandle, ResultMsg, SessionEvent, SessionState, Update, start_control,
    },
    desktop::{MouseButton, NormPoint, Rect},
    models::{
        Brain, BrainEvent, BrainInput, Ctx, ModelBundle, ModelCapabilities, ModelError,
        ProfileConfig, Target, aggregate, brain, speech,
    },
};
use futures::{
    SinkExt, StreamExt,
    channel::mpsc::{UnboundedReceiver, UnboundedSender, unbounded},
};
use serde_json::{Value, json};
use tokio::{
    net::{TcpListener, TcpStream},
    time::{Instant, timeout},
};
use tokio_tungstenite::{WebSocketStream, accept_async, tungstenite::Message};

type Socket = WebSocketStream<TcpStream>;

async fn receive(socket: &mut Socket) -> Value {
    let message = timeout(Duration::from_secs(3), socket.next())
        .await
        .expect("no response from Live adapter")
        .unwrap()
        .unwrap();
    serde_json::from_slice(&message.into_data()).unwrap()
}

async fn send(socket: &mut Socket, value: Value) {
    socket.send(Message::text(value.to_string())).await.unwrap();
}

async fn adapter() -> (TcpListener, Arc<dyn Brain>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let profile = ProfileConfig {
        adapter: "gemini-live".into(),
        model: Some("fixture".into()),
        api_key_env: None,
        endpoint: Some(format!("ws://{}", listener.local_addr().unwrap())),
        thinking: None,
        reasoning_effort: None,
        voice: None,
    };
    let brain = brain::build(&profile, Some("fixture")).unwrap();

    (listener, brain)
}

async fn handshake(listener: &TcpListener) -> (Socket, Value) {
    let (stream, _) = timeout(Duration::from_secs(3), listener.accept())
        .await
        .unwrap()
        .unwrap();
    let mut socket = accept_async(stream).await.unwrap();
    let declarations =
        receive(&mut socket).await["setup"]["tools"][0]["functionDeclarations"].take();
    send(&mut socket, json!({"setupComplete":{}})).await;

    (socket, declarations)
}

struct Live {
    socket: Socket,
    input: UnboundedSender<BrainInput>,
    events: UnboundedReceiver<Result<BrainEvent, ModelError>>,
    declarations: Value,
}

impl Live {
    async fn open() -> Self {
        let (listener, brain) = adapter().await;
        let ctx = Ctx {
            session_id: "test".into(),
            generation_id: 1,
            deadline: Instant::now() + Duration::from_secs(5),
            cancellation_token: Default::default(),
        };
        let (input, rx) = unbounded();
        let (tx, events) = unbounded();
        let mut output = brain.open(ctx, rx.boxed());
        tokio::spawn(async move {
            while let Some(event) = output.next().await {
                if tx.unbounded_send(event).is_err() {
                    break;
                }
            }
        });
        let (socket, declarations) = handshake(&listener).await;
        Self {
            socket,
            input,
            events,
            declarations,
        }
    }

    async fn call(&mut self, id: &str, name: &str, args: Value) {
        send(
            &mut self.socket,
            json!({"toolCall":{"functionCalls":[{"id":id,"name":name,"args":args}]}}),
        )
        .await;
    }

    async fn rejected(&mut self, name: &str, args: Value, reason: &str) {
        self.call("retry", name, args).await;
        let reply = receive(&mut self.socket).await;
        let response = &reply["toolResponse"]["functionResponses"][0];
        assert_eq!(response["id"], "retry");
        assert_eq!(response["name"], name);
        let error = response["response"]["error"].as_str().unwrap();
        assert!(error.contains(reason), "{error}");
        assert!(!error.contains("PRIVATE"));
    }

    async fn accepted(&mut self, name: &str, args: Value, seq: u64) -> Update {
        self.call("retry", name, args).await;
        let BrainEvent::Update { envelope, update } = self.events.next().await.unwrap().unwrap()
        else {
            panic!("expected a corrected tool call");
        };
        assert_eq!(envelope.command_id, "retry");
        assert_eq!(envelope.seq, seq);
        self.input
            .unbounded_send(BrainInput::ToolResult {
                command_id: envelope.command_id,
                result: ResultMsg::Failed("fixture".into()),
            })
            .unwrap();
        let reply = receive(&mut self.socket).await;
        let response = &reply["toolResponse"]["functionResponses"][0];
        assert_eq!(response["id"], "retry");
        assert_eq!(response["name"], name);
        assert_eq!(response["response"]["result"]["status"], "failed");
        update
    }
}

#[tokio::test]
async fn live_reads_norm1000_points_and_ignores_placeholder_button() {
    let mut live = Live::open().await;
    assert_eq!(
        live.accepted(
            "click",
            json!({"button":"<string>","target":{"point":{"x":154,"y":947}}}),
            1
        )
        .await,
        Update::Ready(Action::Click {
            target: Target::Point(NormPoint { x: 0.154, y: 0.947 }),
            button: MouseButton::Left,
            count: 1,
        })
    );
}

#[tokio::test]
async fn live_rejects_out_of_range_click_then_runs_a_correction_on_the_same_socket() {
    let mut live = Live::open().await;
    live.rejected(
        "click",
        json!({"target":{"point":{"x":1925,"y":20}}}),
        "[0,1]",
    )
    .await;
    assert_eq!(
        live.accepted(
            "click",
            json!({"target":{"point":{"x":0.925,"y":0.02}},"count":1.0}),
            1
        )
        .await,
        Update::Ready(Action::Click {
            target: Target::Point(NormPoint { x: 0.925, y: 0.02 }),
            button: MouseButton::Left,
            count: 1,
        })
    );
    send(
        &mut live.socket,
        json!({"serverContent":{"turnComplete":true}}),
    )
    .await;
    assert_eq!(
        live.events.next().await.unwrap().unwrap(),
        BrainEvent::Finished
    );
}

#[tokio::test]
async fn live_accepts_exact_integral_numbers_and_unambiguous_queries() {
    let mut live = Live::open().await;
    assert_eq!(
        live.accepted(
            "box",
            json!({"bounds":{"x":-5.0,"y":0,"width":8.0,"height":1}}),
            1
        )
        .await,
        Update::Ready(Action::Box {
            bounds: Rect {
                x: -5,
                y: 0,
                width: 8,
                height: 1
            }
        })
    );
    assert_eq!(
        live.accepted("scroll", json!({"target":"Confirm","delta":-2.0}), 2)
            .await,
        Update::Ready(Action::Scroll {
            target: Target::Query("Confirm".into()),
            delta: -2
        })
    );
    assert_eq!(
        live.accepted("wait", json!({"ms":10.0}), 3).await,
        Update::Ready(Action::Wait(Duration::from_millis(10)))
    );
    assert_eq!(
        live.accepted(
            "click",
            json!({"target":{"query":"Ok"},"button":null,"count":null}),
            4
        )
        .await,
        Update::Ready(Action::Click {
            target: Target::Query("Ok".into()),
            button: MouseButton::Left,
            count: 1,
        })
    );
    assert_eq!(
        live.accepted("inspect", json!({"target":null}), 5).await,
        Update::Ready(Action::Inspect { target: None })
    );
}

#[tokio::test]
async fn live_declares_normalized_points_pixel_bounds_and_integer_constraints() {
    let live = Live::open().await;
    let properties = |name: &str| {
        &live
            .declarations
            .as_array()
            .unwrap()
            .iter()
            .find(|tool| tool["name"] == name)
            .unwrap()["parameters"]["properties"]
    };
    let click = properties("click");
    assert_eq!(click["count"]["minimum"], 1);
    assert_eq!(click["count"]["maximum"], 255);
    assert!(click["target"].get("minProperties").is_none());
    assert!(click["target"].get("maxProperties").is_none());
    let point = &click["target"]["properties"]["point"];
    for axis in ["x", "y"] {
        assert_eq!(point["properties"][axis]["minimum"], 0);
        assert_eq!(point["properties"][axis]["maximum"], 1);
    }
    assert_eq!(point, &properties("circle")["center"]);
    assert_eq!(
        properties("box")["bounds"]["properties"]["width"]["minimum"],
        1
    );
    assert_eq!(properties("wait")["ms"]["minimum"], 0);
    assert!(properties("key")["chord"].get("minItems").is_none());
    assert!(
        properties("semantic_action")["intent"]
            .get("minLength")
            .is_none()
    );
    assert_eq!(properties("semantic_action")["target"]["type"], "string");
}

#[tokio::test]
async fn live_only_counts_consecutive_bad_calls_and_reports_even_the_last_error() {
    let mut live = Live::open().await;
    live.rejected("key", json!({"chord":"Alt+F4"}), "array")
        .await;
    live.rejected("click", json!({"target":{"x":0,"y":1}}), "point")
        .await;
    assert_eq!(
        live.accepted("key", json!({"chord":["Alt","F4"]}), 1).await,
        Update::Ready(Action::Key {
            chord: vec!["Alt".into(), "F4".into()]
        })
    );
    for _ in 0..3 {
        live.rejected("click", json!({"target":"button","count":0}), "[1,255]")
            .await;
    }
    assert!(
        matches!(live.events.next().await, Some(Err(ModelError::Protocol(reason)))
        if reason.contains("3 consecutive"))
    );
    assert!(live.events.next().await.is_none());
}

#[tokio::test]
async fn live_rejects_the_whole_malformed_batch_and_reserves_no_ids() {
    let mut live = Live::open().await;
    send(
        &mut live.socket,
        json!({"toolCall":{"functionCalls":[
            {"id":"retry","name":"text","args":{"text":"must not run"}},
            {"id":"bad","name":"drag","args":{"from":"handle","to":{"point":{"x":1,"y":1.01}}}}
        ]}}),
    )
    .await;
    let reply = receive(&mut live.socket).await;
    let responses = reply["toolResponse"]["functionResponses"]
        .as_array()
        .unwrap();
    assert_eq!(responses.len(), 2);
    assert_eq!(responses[0]["id"], "retry");
    assert!(
        responses[0]["response"]["error"]
            .as_str()
            .unwrap()
            .contains("Skipped")
    );
    assert_eq!(responses[1]["id"], "bad");
    assert!(
        responses[1]["response"]["error"]
            .as_str()
            .unwrap()
            .contains("to.point.y")
    );
    send(
        &mut live.socket,
        json!({"toolCallCancellation":{"ids":["bad","retry"]}}),
    )
    .await;
    assert_eq!(
        live.accepted("inspect", json!({}), 1).await,
        Update::Ready(Action::Inspect { target: None })
    );
}

#[tokio::test]
async fn live_duplicate_ids_still_fail_closed_before_any_update() {
    let mut live = Live::open().await;
    send(
        &mut live.socket,
        json!({"toolCall":{"functionCalls":[
            {"id":"one","name":"clear"},{"id":"one","name":"stop"}
        ]}}),
    )
    .await;
    assert!(
        matches!(live.events.next().await, Some(Err(ModelError::Protocol(reason)))
        if reason.contains("Duplicate"))
    );
}

#[tokio::test]
async fn malformed_arguments_point_to_the_field_and_never_consume_a_sequence_number() {
    let mut live = Live::open().await;
    let cases = [
        ("move", json!({"target":"  "}), "query"),
        (
            "move",
            json!({"target":{"point":{"x":-0.01,"y":0}}}),
            "target.point.x",
        ),
        (
            "click",
            json!({"target":{"query":"ok","point":{"x":1,"y":1}}}),
            "exactly one",
        ),
        ("click", json!({"target":"ok","button":"PRIVATE"}), "button"),
        (
            "click",
            json!({"target":"ok","button":{"left":null}}),
            "button",
        ),
        ("click", json!({"target":"ok","count":256}), "[1,255]"),
        ("click", json!({"target":"ok","count":1.5}), "count"),
        (
            "scroll",
            json!({"target":"ok","delta":2147483648_i64}),
            "delta",
        ),
        ("key", json!({"chord":["Alt","  "]}), "chord"),
        ("key", json!({"chord":[]}), "chord"),
        ("wait", json!({"ms":-1}), "ms"),
        ("wait", json!({"ms":0.01}), "ms"),
        ("wait", json!({"ms":"123"}), "ms"),
        (
            "circle",
            json!({"center":{"x":0,"y":0},"radius_px":0}),
            "radius_px",
        ),
        (
            "box",
            json!({"bounds":{"x":-1,"y":0,"width":0,"height":2}}),
            "width",
        ),
        (
            "box",
            json!({"bounds":{"x":0.3,"y":0,"width":1,"height":2}}),
            "bounds.x",
        ),
        (
            "arrow",
            json!({"from":{"x":0,"y":1},"to":{"x":0,"y":1.5}}),
            "to.y",
        ),
        (
            "label",
            json!({"at":{"x":"PRIVATE","y":0},"text":"PRIVATE"}),
            "at.x",
        ),
        (
            "semantic_action",
            json!({"intent":"focus_window","target":"PRIVATE"}),
            "expected_effect",
        ),
        (
            "semantic_action",
            json!({"intent":"focus_window","target":{"query":"PRIVATE"},"expected_effect":"focused"}),
            "target",
        ),
        ("text", json!(["PRIVATE"]), "object"),
        ("unknown", json!({}), "declared"),
    ];
    for (i, (name, args, hint)) in cases.into_iter().enumerate() {
        live.rejected(name, args, hint).await;
        assert_eq!(
            live.accepted("clear", json!({}), i as u64 + 1).await,
            Update::Ready(Action::Clear)
        );
    }
}

#[tokio::test]
async fn rejected_tool_warnings_include_field_diagnostics_without_private_payloads() {
    use std::sync::Mutex;

    #[derive(Clone, Default)]
    struct Log(Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for Log {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().write(bytes)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let log = Log::default();
    let writer = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .without_time()
        .with_ansi(false)
        .with_max_level(tracing::Level::WARN)
        .with_writer(move || writer.clone())
        .finish();
    tracing::subscriber::set_global_default(subscriber).unwrap();
    let mut live = Live::open().await;
    live.rejected(
        "label",
        json!({
            "at":{"x":1900,"y":0.5},
            "text":"PRIVATE label",
            "PRIVATE key":{"data":"QUJD".repeat(4096)}
        }),
        "at.x",
    )
    .await;
    live.rejected(
        "click",
        json!({
            "target":{"query":"PRIVATE query"},
            "button":"PRIVATE value"
        }),
        "button",
    )
    .await;

    let output = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
    assert!(!output.contains("PRIVATE") && !output.contains("QUJD"));
    assert!(
        output.contains("WARN") && output.contains("tool=\"label\""),
        "{output:?}"
    );
    assert!(output.contains("reason=") && output.contains("at.x"));
    assert!(output.contains("args=") && output.contains("900"));
    assert!(output.contains("button must be left"));
}

async fn duplex() -> (Arc<support::Harness>, ControlHandle, Socket) {
    let (listener, brain) = adapter().await;
    let io = Arc::new(support::Harness::default());
    let passthrough = ProfileConfig {
        adapter: "passthrough".into(),
        model: None,
        api_key_env: None,
        endpoint: None,
        thinking: None,
        reasoning_effort: None,
        voice: None,
    };
    let control = start_control(
        support::config(),
        io.clone(),
        io.clone(),
        Some(io.clone()),
        ModelBundle {
            brain,
            speech: speech::build(&passthrough, None).unwrap(),
            motor: io.clone(),
            verify: io.clone(),
            capabilities: ModelCapabilities {
                speech_input: true,
                brain_audio_input: true,
                ..Default::default()
            },
        },
    )
    .await
    .unwrap();
    let mic = io.microphones.lock().unwrap()[0].clone();
    mic.unbounded_send(vec![2_048; 4_800]).unwrap();
    let (mut socket, _) = handshake(&listener).await;
    assert!(receive(&mut socket).await["realtimeInput"]["audio"].is_object());
    assert!(receive(&mut socket).await["realtimeInput"]["video"].is_object());
    (io, control, socket)
}

async fn pcm(io: &support::Harness, socket: &mut Socket, sample: i16) {
    io.microphones.lock().unwrap()[0]
        .unbounded_send(vec![sample])
        .unwrap();
    assert_eq!(
        receive(socket).await["realtimeInput"]["audio"]["data"],
        STANDARD.encode(sample.to_le_bytes())
    );
}

#[tokio::test]
async fn duplex_correction_requires_local_confirm_then_barge_in_keeps_the_same_socket() {
    let (io, control, mut socket) = duplex().await;
    let mut events = control.events().await.unwrap();

    send(
        &mut socket,
        json!({"toolCall":{"functionCalls":[{
            "id":"bad","name":"click","args":{"target":{"point":{"x":1600,"y":1800}}}
        }]}}),
    )
    .await;
    assert!(
        receive(&mut socket).await["toolResponse"]["functionResponses"][0]["response"]["error"]
            .is_string()
    );
    send(
        &mut socket,
        json!({"toolCall":{"functionCalls":[{
            "id":"corrected","name":"click","args":{"target":"Delete"}
        }]}}),
    )
    .await;
    assert!(matches!(
        timeout(Duration::from_secs(2), events.recv())
            .await
            .unwrap()
            .unwrap(),
        SessionEvent::State(SessionState::Reviewing)
    ));
    let review = control.status().await.unwrap().review_id.unwrap();
    assert!(io.applied.lock().unwrap().is_empty());
    assert!(control.confirm_review(review + 1).await.is_err());
    assert!(io.applied.lock().unwrap().is_empty());
    control.confirm_review(review).await.unwrap();
    let answer = receive(&mut socket).await;
    let response = &answer["toolResponse"]["functionResponses"][0];
    assert_eq!(response["id"], "corrected");
    assert_eq!(response["response"]["result"]["status"], "verified");
    assert_eq!(io.applied.lock().unwrap().len(), 1);

    let before = control.status().await.unwrap();
    let mut events = control.events().await.unwrap();
    pcm(&io, &mut socket, 10).await;
    send(&mut socket, json!({"serverContent":{"interrupted":true}})).await;
    // The interrupted reply can still end after the next utterance has begun.
    send(&mut socket, json!({"serverContent":{"turnComplete":true}})).await;
    send(
        &mut socket,
        json!({"serverContent":{"outputTranscription":{"text":"new turn"}}}),
    )
    .await;
    assert!(matches!(
        timeout(Duration::from_secs(2), events.recv())
            .await
            .unwrap()
            .unwrap(),
        SessionEvent::Text(text) if text == "new turn"
    ));
    let after = control.status().await.unwrap();
    assert_eq!(after.state, SessionState::Running);
    assert!(after.generation_id > before.generation_id);
    assert_eq!(after.observation_id, None);
    assert_eq!(io.microphones.lock().unwrap().len(), 1);
    pcm(&io, &mut socket, 11).await;
    send(
        &mut socket,
        json!({"toolCall":{"functionCalls":[{"id":"next","name":"inspect"}]}}),
    )
    .await;
    let response = receive(&mut socket).await;
    let call = &response["toolResponse"]["functionResponses"][0];
    assert_eq!(call["id"], "next");
    assert_eq!(call["response"]["result"]["status"], "executed");
    control.stop().await.unwrap();
}

#[tokio::test]
async fn live_withdrawal_during_review_prevents_execution_on_confirm() {
    let (io, control, mut socket) = duplex().await;
    let mut events = control.events().await.unwrap();
    send(
        &mut socket,
        json!({"toolCall":{"functionCalls":[
            {"id":"review","name":"key","args":{"chord":["Delete"]}}
        ]}}),
    )
    .await;
    assert!(matches!(
        timeout(Duration::from_secs(2), events.recv())
            .await
            .unwrap()
            .unwrap(),
        SessionEvent::State(SessionState::Reviewing)
    ));
    let id = control.status().await.unwrap().review_id.unwrap();
    send(
        &mut socket,
        json!({"toolCallCancellation":{"ids":["review"]}}),
    )
    .await;
    // A diagnostic response proves the adapter read the preceding cancellation.
    send(
        &mut socket,
        json!({"toolCall":{"functionCalls":[
            {"id":"bad","name":"click","args":{}}
        ]}}),
    )
    .await;
    assert_eq!(
        receive(&mut socket).await["toolResponse"]["functionResponses"][0]["id"],
        "bad"
    );
    assert_eq!(control.status().await.unwrap().review_id, Some(id));
    let captures = io.captures.load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(
        control.confirm_review(id).await.unwrap(),
        ResultMsg::Failed("Tool call cancelled before confirmation".into())
    );
    assert_eq!(
        io.captures.load(std::sync::atomic::Ordering::Relaxed),
        captures
    );
    assert_eq!(control.status().await.unwrap().state, SessionState::Paused);
    assert!(io.applied.lock().unwrap().is_empty());
    control.stop().await.unwrap();
}

#[tokio::test]
async fn live_replacement_turn_gets_a_fresh_deadline_for_the_same_mic_and_socket() {
    let (io, control, mut socket) = duplex().await;
    let mut events = control.events().await.unwrap();
    let limit = support::config().model_timeout;
    tokio::time::pause();
    tokio::time::advance(limit - Duration::from_secs(5)).await;
    tokio::time::resume();
    pcm(&io, &mut socket, 101).await;
    send(&mut socket, json!({"serverContent":{"interrupted":true}})).await;
    send(
        &mut socket,
        json!({"serverContent":{"outputTranscription":{"text":"next"}}}),
    )
    .await;
    assert!(matches!(
        timeout(Duration::from_secs(2), events.recv()).await.unwrap().unwrap(),
        SessionEvent::Text(s) if s == "next"
    ));
    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(6)).await;
    tokio::time::resume();
    tokio::task::yield_now().await;
    assert_eq!(control.status().await.unwrap().state, SessionState::Running);
    pcm(&io, &mut socket, 102).await;
    assert_eq!(io.microphones.lock().unwrap().len(), 1);
    tokio::time::pause();
    tokio::time::advance(limit).await;
    assert!(
        matches!(events.recv().await.unwrap(), SessionEvent::Error(s) if s == ModelError::DeadlineExceeded.to_string())
    );
    assert_eq!(control.status().await.unwrap().state, SessionState::Paused);
}

async fn block_action(io: &support::Harness, socket: &mut Socket) {
    send(
        socket,
        json!({"toolCall":{"functionCalls":[
            {"id":"job","name":"text","args":{"text":"slow"}}
        ]}}),
    )
    .await;
    timeout(Duration::from_secs(2), async {
        while !io.trace.lock().unwrap().contains(&"holding") {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    send(
        socket,
        json!({"serverContent":{"outputTranscription":{"text":"queued"}}}),
    )
    .await;
}

#[tokio::test]
async fn live_tool_cancellation_preempts_a_blocked_job_without_answering_the_cancelled_id() {
    let (io, control, mut socket) = duplex().await;
    let mut events = control.events().await.unwrap();
    block_action(&io, &mut socket).await;
    send(&mut socket, json!({"toolCallCancellation":{"ids":["job"]}})).await;
    send(
        &mut socket,
        json!({"toolCall":{"functionCalls":[{"id":"next","name":"inspect"}]}}),
    )
    .await;
    let response = receive(&mut socket).await;
    let call = &response["toolResponse"]["functionResponses"][0];
    assert_eq!(call["id"], "next");
    assert_eq!(call["response"]["result"]["status"], "executed");
    assert!(events.try_recv().is_err());
    assert_eq!(control.status().await.unwrap().state, SessionState::Running);
    assert!(io.tokens.lock().unwrap()[0].is_cancelled());
    assert!(io.applied.lock().unwrap().is_empty());
}

#[tokio::test]
async fn live_protocol_error_behind_queued_output_preempts_a_blocked_job() {
    let (io, control, mut socket) = duplex().await;
    let mut events = control.events().await.unwrap();
    block_action(&io, &mut socket).await;
    send(&mut socket, json!({"toolCall":{"functionCalls":[]}})).await;
    assert!(matches!(
        timeout(Duration::from_secs(2), events.recv()).await.unwrap().unwrap(),
        SessionEvent::Error(s) if s.contains("nonempty functionCalls")
    ));
    assert_eq!(control.status().await.unwrap().state, SessionState::Paused);
    assert!(io.tokens.lock().unwrap()[0].is_cancelled());
    assert!(io.applied.lock().unwrap().is_empty());
}

#[tokio::test]
async fn aggregate_cancellation_is_not_a_live_interruption_even_with_the_same_reason() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gateway = aggregate::build(
        &ProfileConfig {
            adapter: "aggregate".into(),
            model: None,
            api_key_env: None,
            endpoint: Some(format!("ws://{}", listener.local_addr().unwrap())),
            thinking: None,
            reasoning_effort: None,
            voice: None,
        },
        Some("fixture"),
    )
    .unwrap();
    let io = Arc::new(support::Harness::default());
    let control = start_control(support::config(), io.clone(), io.clone(), None, gateway)
        .await
        .unwrap();
    control.command("go".into()).await.unwrap();
    let (stream, _) = timeout(Duration::from_secs(2), listener.accept())
        .await
        .unwrap()
        .unwrap();
    let mut socket = accept_async(stream).await.unwrap();
    assert_eq!(receive(&mut socket).await["input"]["type"], "text");
    assert_eq!(receive(&mut socket).await["input"]["type"], "observation");
    let mut events = control.events().await.unwrap();
    let header = support::envelope(&control.status().await.unwrap());
    send(
        &mut socket,
        json!({
            "type":"update", "envelope":header,
            "update":Update::Cancelled("Tool call cancelled".into())
        }),
    )
    .await;
    assert!(matches!(
        timeout(Duration::from_secs(2), events.recv())
            .await
            .unwrap()
            .unwrap(),
        SessionEvent::State(SessionState::Paused)
    ));
}

#[tokio::test]
async fn live_scroll_requires_whole_nonzero_wheel_ticks_in_range() {
    let mut live = Live::open().await;
    let tools = live.declarations.as_array().unwrap();
    assert!(tools.iter().all(|t| {
        t["parameters"]["properties"]
            .get("finish_on_success")
            .is_none()
    }));
    let scroll = tools.iter().find(|t| t["name"] == "scroll").unwrap();
    assert_eq!(
        scroll["parameters"]["properties"]["delta"],
        json!({"type":"integer","minimum":-20,"maximum":20})
    );
    let args = |delta: Value| json!({"target":"Page","delta":delta});
    // Successful calls reset the consecutive malformed-call limit.
    for (seq, bad, good, expected) in [
        (1, vec![json!(0), json!(-21)], json!(-20), -20),
        (2, vec![json!(21), json!(2147483648_i64)], json!(20), 20),
        (3, vec![json!(1.5)], json!(-2.0), -2),
    ] {
        for delta in bad {
            live.rejected("scroll", args(delta), "delta").await;
        }
        assert!(
            matches!(live.accepted("scroll",args(good),seq).await,Update::Ready(Action::Scroll{delta,..}) if delta==expected)
        );
    }
}
