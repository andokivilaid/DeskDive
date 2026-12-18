use std::{sync::Arc, time::Duration};

use base64::{Engine, engine::general_purpose::STANDARD};
use deskdive::{
    control::{Action, ResultMsg, Update},
    desktop::{NormPoint, Observation, Rect},
    models::{
        Brain, BrainEvent, BrainInput, Ctx, ModelError, ProfileConfig, SpeechEvent, Target, brain,
        speech,
    },
    overlay::OverlayShape,
};
use futures::{SinkExt, StreamExt, TryStreamExt, channel::mpsc::unbounded, stream};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::{TcpListener, TcpStream},
    time::Instant,
};

use tokio_tungstenite::{
    WebSocketStream, accept_hdr_async,
    tungstenite::{
        Error as WsError, Message,
        handshake::server::{ErrorResponse, Request as WsRequest, Response as WsResponse},
        http::StatusCode,
    },
};

fn context() -> Ctx {
    Ctx {
        session_id: "conversation".into(),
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
        scene_revision: 13,
    }
}

fn profile(listener: &TcpListener, adapter: &str) -> ProfileConfig {
    ProfileConfig {
        adapter: adapter.into(),
        model: Some("fixture".into()),
        api_key_env: None,
        endpoint: Some(format!("http://{}/v1", listener.local_addr().unwrap())),
        thinking: None,
        reasoning_effort: None,
        voice: None,
    }
}

async fn bind() -> TcpListener {
    TcpListener::bind("127.0.0.1:0").await.unwrap()
}

struct Request {
    stream: TcpStream,
    head: String,
    body: Vec<u8>,
}

impl Request {
    async fn read(listener: &TcpListener) -> Self {
        let mut stream = BufReader::new(listener.accept().await.unwrap().0);
        let mut head = String::new();
        while !head.ends_with("\r\n\r\n") {
            assert_ne!(stream.read_line(&mut head).await.unwrap(), 0);
        }
        let size = head
            .lines()
            .find_map(|l| l.strip_prefix("content-length: "))
            .unwrap()
            .parse()
            .unwrap();
        let mut body = vec![0; size];
        stream.read_exact(&mut body).await.unwrap();
        Self {
            stream: stream.into_inner(),
            head,
            body,
        }
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap()
    }

    async fn respond(self, mime: &str, data: &str) {
        self.respond_with_status("200 OK", mime, data).await;
    }

    async fn respond_with_status(mut self, status: &str, mime: &str, data: &str) {
        let headers = format!(
            "HTTP/1.1 {status}\r\nContent-Type: {mime}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            data.len()
        );
        self.stream.write_all(headers.as_bytes()).await.unwrap();
        self.stream.write_all(data.as_bytes()).await.unwrap();
    }

    async fn chat(self, deltas: &[Value], reason: &str) {
        let mut data = String::from(": heartbeat\r\n\r\n");
        for delta in deltas {
            let chunk = json!({"choices":[{"index":0,"delta":delta,"finish_reason":null}]});
            data.push_str(&format!("data: {chunk}\r\n\r\n"));
        }
        let finish = json!({"choices":[{"index":0,"delta":{},"finish_reason":reason}]});
        data.push_str(&format!("data: {finish}\n\ndata: [DONE]\n\n"));
        self.respond("text/event-stream", &data).await;
    }
}

async fn run(brain: &dyn Brain, inputs: Vec<BrainInput>) -> Vec<BrainEvent> {
    brain
        .open(context(), stream::iter(inputs).boxed())
        .try_collect()
        .await
        .unwrap()
}

#[tokio::test]
async fn deepseek_fast_uses_low_detail_and_replays_only_fast_messages() {
    let listener = bind().await;
    let brain = brain::build(&profile(&listener, "deepseek-chat"), Some("test-key")).unwrap();
    let server = tokio::spawn(async move {
        let first = Request::read(&listener).await;
        assert!(first.head.starts_with("POST /v1/chat/completions HTTP/1.1"));
        assert!(first.head.contains("authorization: Bearer test-key\r\n"));
        let body = first.json();
        assert_eq!(body["model"], "fixture");
        assert_eq!(body["thinking"], json!({"type":"disabled"}));
        assert_eq!(body["stream"], true);
        assert!(body.get("extra_body").is_none() && body.get("reasoning_effort").is_none());
        assert!(!body["tools"].as_array().unwrap().is_empty());
        let content = &body["messages"][0]["content"];
        assert_eq!(content[0]["text"], "Where?");
        assert_eq!(content[1]["image_url"]["detail"], "low");
        let data = content[1]["image_url"]["url"]
            .as_str()
            .unwrap()
            .strip_prefix("data:image/jpeg;base64,")
            .unwrap();
        let image = image::load_from_memory(&STANDARD.decode(data).unwrap()).unwrap();
        assert_eq!((image.width(), image.height()), (512, 256));
        first
            .chat(&[json!({"content":"Up"}), json!({"content":" ↑"})], "stop")
            .await;
        let second = Request::read(&listener).await;
        let messages = second.json()["messages"].clone();
        assert_eq!(messages[1], json!({"role":"assistant","content":"Up ↑"}));
        assert_eq!(messages[2], json!({"role":"user","content":"again"}));
        second.chat(&[json!({"content":"ok"})], "stop").await;
    });
    let events = run(
        &*brain,
        vec![
            frame(45, 1024, 512),
            BrainInput::Text("Where?".into()),
            BrainInput::Text("again".into()),
        ],
    )
    .await;
    assert_eq!(
        events,
        [
            BrainEvent::TextDelta("Up".into()),
            BrainEvent::TextDelta(" ↑".into()),
            BrainEvent::Finished,
            BrainEvent::TextDelta("ok".into()),
            BrainEvent::Finished
        ]
    );
    server.await.unwrap();
}

fn tool_result(id: &str) -> BrainInput {
    BrainInput::ToolResult {
        command_id: id.into(),
        result: ResultMsg::Failed("try again".into()),
    }
}

fn chat_tool(id: &str, name: &str, arguments: &str) -> Value {
    json!({"tool_calls":[{
        "index":0,"id":id,"type":"function","function":{"name":name,"arguments":arguments}
    }]})
}

#[tokio::test]
async fn thinking_replays_every_assistant_and_serializes_batched_tools_across_streams() {
    let listener = bind().await;
    let mut p = profile(&listener, "deepseek-chat");
    let fast = brain::build(&p, Some("test")).unwrap();
    p.thinking = Some(true);
    let reasoning = brain::build(&p, Some("test")).unwrap();
    let server = tokio::spawn(async move {
        let start = Request::read(&listener).await;
        let body = start.json();
        assert_eq!(body["thinking"], json!({"type":"enabled"}));
        assert_eq!(body["reasoning_effort"], "low");
        assert!(body.get("extra_body").is_none());
        start
            .chat(
                &[
                    json!({"reasoning_content":"  line\n"}),
                    json!({"reasoning_content":"β\t "}),
                    json!({"content":"ready"}),
                ],
                "stop",
            )
            .await;

        let tools = Request::read(&listener).await;
        let body = tools.json();
        assert_eq!(body["messages"][1]["reasoning_content"], "  line\nβ\t ");
        tools.chat(&[
            json!({"reasoning_content":"first "}),
            json!({"tool_calls":[{"index":1,"id":"b","type":"function","function":{"name":"text","arguments":"{\"text\":"}}]}),
            json!({"reasoning_content":"\n plan ", "tool_calls":[{"index":0,"id":"a","type":"function","function":{"name":"move","arguments":"{\"target\":{"}}]}),
            json!({"tool_calls":[
                {"index":0,"function":{"arguments":"\"point\":{\"x\":0.2,\"y\":0.3}}}"}},
                {"index":1,"function":{"arguments":"\"hello\"}"}}]}),
        ],"tool_calls").await;

        let other = Request::read(&listener).await;
        let body = other.json();
        assert_eq!(body["thinking"], json!({"type":"disabled"}));
        assert_eq!(body["messages"], json!([{"role":"user","content":"fast"}]));
        other.chat(&[json!({"content":"quick"})], "stop").await;

        let after = Request::read(&listener).await;
        let body = after.json();
        assert_eq!(body["messages"].as_array().unwrap().len(), 6);
        assert_eq!(body["messages"][3]["reasoning_content"], "first \n plan ");
        assert_eq!(body["messages"][3]["tool_calls"][0]["id"], "a");
        assert_eq!(
            body["messages"][3]["tool_calls"][1]["function"]["arguments"],
            r#"{"text":"hello"}"#
        );
        assert_eq!(body["messages"][4]["role"], "tool");
        assert_eq!(body["messages"][4]["tool_call_id"], "a");
        assert_eq!(body["messages"][5]["tool_call_id"], "b");
        assert!(
            body["messages"][5]["content"]
                .as_str()
                .unwrap()
                .contains("try again")
        );
        after.chat(&[json!({"reasoning_content":"next\n", "tool_calls":[{"index":0,"id":"c","type":"function","function":{"name":"inspect","arguments":"{}"}}]})],"tool_calls").await;

        let last = Request::read(&listener).await;
        let body = last.json();
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 8);
        assert_eq!(messages[1]["reasoning_content"], "  line\nβ\t ");
        assert_eq!(messages[3]["reasoning_content"], "first \n plan ");
        assert_eq!(messages[6]["reasoning_content"], "next\n");
        assert_eq!(messages[7]["tool_call_id"], "c");
        assert!(!body.to_string().contains("quick"));
        last.chat(
            &[json!({"reasoning_content":"final","content":"done"})],
            "stop",
        )
        .await;
    });
    let turns = run(
        &*reasoning,
        vec![
            BrainInput::Text("start".into()),
            frame(42, 16, 16),
            BrainInput::Text("plan".into()),
        ],
    )
    .await;
    assert_eq!(
        &turns[..2],
        &[BrainEvent::TextDelta("ready".into()), BrainEvent::Finished]
    );
    let action = |event: &BrainEvent, id: &str, seq, expected| {
        let BrainEvent::Update { envelope, update } = event else {
            panic!("expected control event")
        };
        assert_eq!(envelope.session_id, "conversation");
        assert_eq!(envelope.generation_id, 7);
        assert_eq!(envelope.seq, seq);
        assert_eq!(envelope.command_id, id);
        assert_eq!(envelope.observation_id, Some(42));
        assert_eq!(envelope.scene_revision, 13);
        assert_eq!(update, &Update::Ready(expected));
    };
    action(
        &turns[2],
        "a",
        1,
        Action::Move {
            target: Target::Point(NormPoint { x: 0.2, y: 0.3 }),
        },
    );
    action(&turns[3], "b", 2, Action::Text("hello".into()));
    run(&*fast, vec![BrainInput::Text("fast".into())]).await;
    let next = run(
        &*reasoning,
        vec![tool_result("a"), tool_result("b"), tool_result("c")],
    )
    .await;
    action(&next[0], "c", 3, Action::Inspect { target: None });
    assert_eq!(
        &next[1..],
        &[BrainEvent::TextDelta("done".into()), BrainEvent::Finished]
    );
    server.await.unwrap();
}

#[tokio::test]
async fn missing_reasoning_or_malformed_batch_never_publishes_an_action() {
    for missing in [true, false] {
        let listener = bind().await;
        let mut p = profile(&listener, "deepseek-chat");
        p.thinking = Some(true);
        let model = brain::build(&p, Some("test")).unwrap();
        let server = tokio::spawn(async move {
            let request = Request::read(&listener).await;
            let mut delta = json!({"tool_calls":[{"index":0,"id":"ok","function":{"name":"stop","arguments":"{}"}}]});
            if !missing {
                delta["reasoning_content"] = json!("safe");
                delta["tool_calls"].as_array_mut().unwrap().push(
                    json!({"index":1,"id":"broken","function":{"name":"text","arguments":"{"}}),
                );
            }
            request.chat(&[delta], "tool_calls").await;
        });
        let mut out = model.open(
            context(),
            stream::iter([BrainInput::Text("test".into())]).boxed(),
        );
        assert!(matches!(
            out.next().await,
            Some(Err(ModelError::Protocol(_)))
        ));
        assert!(out.next().await.is_none());
        server.await.unwrap();
    }
}

#[tokio::test]
async fn openai_and_cerebras_stream_before_the_response_finishes() {
    for adapter in ["openai-compat", "cerebras"] {
        let listener = bind().await;
        let model = brain::build(&profile(&listener, adapter), Some("test")).unwrap();
        let (release, wait) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            let mut request = Request::read(&listener).await;
            assert!(request.head.starts_with("POST /v1/chat/completions "));
            assert!(request.head.contains("authorization: Bearer test\r\n"));
            assert!(request.json().get("thinking").is_none());
            let first = "data: {\"choices\":[{\"delta\":{\"content\":\"面\"}}]}\r\n\r\n";
            let end = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n";
            let headers = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n",
                first.len() + end.len()
            );
            request.stream.write_all(headers.as_bytes()).await.unwrap();
            let mid = first.find('面').unwrap() + 1;
            request
                .stream
                .write_all(&first.as_bytes()[..mid])
                .await
                .unwrap();
            tokio::task::yield_now().await;
            request
                .stream
                .write_all(&first.as_bytes()[mid..])
                .await
                .unwrap();
            wait.await.unwrap();
            request.stream.write_all(end.as_bytes()).await.unwrap();
        });
        let mut events = model.open(
            context(),
            stream::iter([BrainInput::Text("hi".into())]).boxed(),
        );
        assert_eq!(
            events.try_next().await.unwrap(),
            Some(BrainEvent::TextDelta("面".into()))
        );
        release.send(()).unwrap();
        assert_eq!(events.try_next().await.unwrap(), Some(BrainEvent::Finished));
        server.await.unwrap();
    }
}

#[tokio::test]
async fn openai_resizes_and_replaces_screens_including_post_tool_images() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener, "openai-compat"), None).unwrap();
    let server = tokio::spawn(async move {
        let first = Request::read(&listener).await;
        let body = first.json();
        let image = &body["messages"][0]["content"][1]["image_url"];
        assert_eq!(image["detail"], "auto");
        let jpeg = image["url"]
            .as_str()
            .unwrap()
            .strip_prefix("data:image/jpeg;base64,")
            .unwrap();
        let decoded = image::load_from_memory(&STANDARD.decode(jpeg).unwrap()).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (1024, 512));
        first
            .chat(&[chat_tool("inspect", "inspect", "{}")], "tool_calls")
            .await;

        let post_tool = Request::read(&listener).await;
        let body = post_tool.json();
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages[0], json!({"role":"user","content":"look"}));
        assert_eq!(messages[1]["tool_calls"][0]["id"], "inspect");
        assert_eq!(messages[2]["tool_call_id"], "inspect");
        assert_eq!(messages[3]["role"], "user");
        let blocks = messages[3]["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0]["type"], "image_url");
        post_tool.chat(&[json!({"content":"seen"})], "stop").await;

        let fresh = Request::read(&listener).await;
        let body = fresh.json();
        let fresh_messages = body["messages"].as_array().unwrap();
        assert_eq!(fresh_messages[..3], messages[..3]);
        assert_eq!(
            fresh_messages[3],
            json!({"role":"user","content":"[prior screenshot omitted]"})
        );
        assert_eq!(fresh_messages[5]["content"][1]["type"], "image_url");
        fresh.chat(&[json!({"content":"updated"})], "stop").await;

        let follow = Request::read(&listener).await;
        let body = follow.json();
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(&messages[..fresh_messages.len()], fresh_messages);
        assert_eq!(messages[7], json!({"role":"user","content":"follow up"}));
        follow.chat(&[json!({"content":"done"})], "stop").await;
    });
    run(
        &*model,
        vec![
            frame(1, 2048, 1024),
            BrainInput::Text("look".into()),
            frame(2, 8, 8),
            tool_result("inspect"),
            frame(3, 12, 8),
            BrainInput::Text("look again".into()),
            BrainInput::Text("follow up".into()),
        ],
    )
    .await;
    server.await.unwrap();
}

#[tokio::test]
async fn anthropic_reassembles_json_deltas_and_returns_tool_results_as_user_content() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener, "anthropic"), Some("test")).unwrap();
    let server = tokio::spawn(async move {
        let req = Request::read(&listener).await;
        assert!(req.head.starts_with("POST /v1/messages "));
        assert!(req.head.contains("x-api-key: test\r\n"));
        assert!(req.head.contains("anthropic-version: 2023-06-01\r\n"));
        assert!(!req.head.contains("authorization"));
        assert_eq!(
            req.json()["messages"][0]["content"][1]["source"]["media_type"],
            "image/jpeg"
        );
        assert!(req.json()["tools"][0]["input_schema"].is_object());
        req.respond("text/event-stream",r#"event: message_start
data: {"type":"message_start","message":{"role":"assistant"}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"look"}}

event: content_block_start
data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"t1","name":"text","input":{}}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"text\":"}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"\"go\"}"}}

event: content_block_stop
data: {"type":"content_block_stop","index":1}

event: message_stop
data: {"type":"message_stop"}

"#).await;
        let req = Request::read(&listener).await;
        let messages = &req.json()["messages"];
        assert_eq!(
            messages[1]["content"][1],
            json!({"type":"tool_use","id":"t1","name":"text","input":{"text":"go"}})
        );
        assert_eq!(messages[2]["role"], "user");
        assert_eq!(messages[2]["content"][0]["tool_use_id"], "t1");
        assert_eq!(messages[2]["content"][1]["type"], "image");
        let done = concat!(
            "data: {\"type\":\"content_block_start\",\"content_block\":{\"type\":\"text\",\"text\":\"done\"}}\n\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );
        req.respond("text/event-stream", "data: {\"type\":\"message_stop\"}\n\n")
            .await;

        let req = Request::read(&listener).await;
        let pruned = &req.json()["messages"];
        assert_eq!(
            pruned[0]["content"],
            json!([{"type":"text","text":"start"}])
        );
        assert_eq!(pruned[1], messages[1]);
        assert_eq!(pruned[2]["role"], "user");
        assert_eq!(pruned[2]["content"], json!([messages[2]["content"][0]]));
        assert_eq!(pruned[3], json!({"role":"assistant","content":[]}));
        assert_eq!(pruned[4]["content"][1]["type"], "image");
        req.respond("text/event-stream", done).await;
    });
    let output = run(
        &*model,
        vec![
            frame(8, 8, 8),
            BrainInput::Text("start".into()),
            frame(9, 9, 8),
            tool_result("t1"),
            frame(10, 10, 8),
            BrainInput::Text("check again".into()),
        ],
    )
    .await;
    assert_eq!(output[0], BrainEvent::TextDelta("look".into()));
    assert!(
        matches!(&output[1],BrainEvent::Update{update:Update::Ready(Action::Text(text)),..} if text == "go")
    );
    assert_eq!(output[2], BrainEvent::Finished);
    assert_eq!(output[4], BrainEvent::Finished);
    server.await.unwrap();
}

#[tokio::test]
async fn ollama_streams_ndjson_and_round_trips_named_tool_results_without_cloud_auth() {
    let listener = bind().await;
    let mut p = profile(&listener, "ollama");
    p.endpoint = Some(format!("http://{}", listener.local_addr().unwrap()));
    let model = brain::build(&p, None).unwrap();
    let server = tokio::spawn(async move {
        let req = Request::read(&listener).await;
        assert!(req.head.starts_with("POST /api/chat "));
        assert!(!req.head.contains("authorization"));
        assert!(req.json()["messages"][0]["images"][0].is_string());
        req.respond("application/x-ndjson",r#"{"message":{"role":"assistant","content":"Hi"},"done":false}
{"message":{"role":"assistant","tool_calls":[{"function":{"name":"inspect","arguments":{}}}]},"done":false}
{"message":{"role":"assistant","content":""},"done":true}
"#).await;
        let req = Request::read(&listener).await;
        let messages = &req.json()["messages"];
        assert_eq!(
            messages[1]["tool_calls"][0]["function"]["arguments"],
            json!({})
        );
        assert_eq!(messages[2]["tool_name"], "inspect");
        assert_eq!(messages[2]["role"], "tool");
        assert!(messages[2]["images"][0].is_string());
        let done = r#"{"message":{"role":"assistant","content":"done"},"done":true}"#;
        req.respond("application/x-ndjson", done).await;

        let req = Request::read(&listener).await;
        let pruned = &req.json()["messages"];
        assert_eq!(pruned[0], json!({"role":"user","content":"hi"}));
        assert_eq!(pruned[1], messages[1]);
        assert!(pruned[2].get("images").is_none());
        assert_eq!(pruned[2]["tool_name"], "inspect");
        assert_eq!(pruned[2]["content"], messages[2]["content"]);
        assert!(pruned[4]["images"][0].is_string());
        req.respond("application/x-ndjson", done).await;
    });
    let first = run(&*model, vec![BrainInput::Text("hi".into()), frame(1, 4, 4)]).await;
    assert_eq!(first[0], BrainEvent::TextDelta("Hi".into()));
    let BrainEvent::Update { envelope, .. } = &first[1] else {
        panic!()
    };
    assert!(!envelope.command_id.is_empty());
    let second = run(
        &*model,
        vec![frame(2, 5, 4), tool_result(&envelope.command_id)],
    )
    .await;
    assert_eq!(
        second,
        [BrainEvent::TextDelta("done".into()), BrainEvent::Finished]
    );
    run(
        &*model,
        vec![frame(3, 6, 4), BrainInput::Text("check again".into())],
    )
    .await;
    server.await.unwrap();
}

#[tokio::test]
async fn transcription_uploads_mono_wav_and_does_not_duplicate_streamed_final_text() {
    let listener = bind().await;
    let stt = speech::build(&profile(&listener, "openai-transcription"), Some("test")).unwrap();
    let server = tokio::spawn(async move {
        let request = Request::read(&listener).await;
        assert!(request.head.starts_with("POST /v1/audio/transcriptions "));
        assert!(request.head.contains("authorization: Bearer test\r\n"));
        assert!(
            request
                .head
                .contains("content-type: multipart/form-data; boundary=")
        );
        let body = String::from_utf8_lossy(&request.body);
        assert!(body.contains("name=\"model\"\r\n\r\nfixture\r\n"));
        assert!(body.contains("name=\"stream\"\r\n\r\ntrue\r\n"));
        assert!(body.contains("name=\"file\"; filename=\"audio.wav\""));
        let offset = request.body.windows(4).position(|w| w == b"RIFF").unwrap();
        let wav = &request.body[offset..];
        assert_eq!(&wav[8..16], b"WAVEfmt ");
        assert_eq!(&wav[20..24], &[1, 0, 1, 0]);
        assert_eq!(&wav[24..28], &16000_u32.to_le_bytes());
        assert_eq!(&wav[34..36], &16_u16.to_le_bytes());
        assert_eq!(&wav[36..44], b"data\x08\0\0\0");
        assert_eq!(&wav[44..52], &[0, 128, 0, 0, 255, 127, 255, 255]);
        request
            .respond(
                "text/event-stream",
                r#"data: {"type":"transcript.text.delta","delta":"he"}

data: {"type":"transcript.text.delta","delta":"llo"}

data: {"type":"transcript.text.done","text":"hello"}

"#,
            )
            .await;
    });
    let out = stt
        .open(
            context(),
            stream::iter([vec![i16::MIN, 0], vec![i16::MAX, -1]]).boxed(),
        )
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(
        out,
        [
            SpeechEvent::SpeechStarted,
            SpeechEvent::Partial("he".into()),
            SpeechEvent::Partial("hello".into()),
            SpeechEvent::Final("hello".into()),
            SpeechEvent::SpeechEnded
        ]
    );
    server.await.unwrap();
}

#[tokio::test]
async fn transcription_remembers_a_successful_non_streaming_retry_across_utterances() {
    for status in [
        "400 Bad Request",
        "422 Unprocessable Content",
        "501 Not Implemented",
    ] {
        let listener = bind().await;
        let mut p = profile(&listener, "openai-transcription");
        p.model = Some("large-v3".into());
        let stt = speech::build(&p, None).unwrap();
        let server = tokio::spawn(async move {
            let probe = Request::read(&listener).await;
            assert!(
                String::from_utf8_lossy(&probe.body).contains("name=\"stream\"\r\n\r\ntrue\r\n")
            );
            let probe_boundary = probe.body.split(|&b| b == b'\r').next().unwrap().to_vec();
            probe
                .respond_with_status(status, "text/plain", "unsupported stream")
                .await;
            for text in ["first", "second"] {
                let request = Request::read(&listener).await;
                assert!(!String::from_utf8_lossy(&request.body).contains("name=\"stream\""));
                assert!(!request.body.starts_with(&probe_boundary));
                let response = json!({"text": text}).to_string();
                request.respond("application/json", &response).await;
            }
        });
        for text in ["first", "second"] {
            let events = stt
                .open(context(), stream::iter([vec![1024]]).boxed())
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            assert_eq!(
                events,
                [
                    SpeechEvent::SpeechStarted,
                    SpeechEvent::Final(text.into()),
                    SpeechEvent::SpeechEnded,
                ]
            );
        }
        server.await.unwrap();
    }
}

#[tokio::test]
async fn transcription_surfaces_a_failed_retry_and_probes_streaming_again() {
    let listener = bind().await;
    let mut p = profile(&listener, "openai-transcription");
    p.model = Some("large-v3".into());
    let stt = speech::build(&p, None).unwrap();
    let server = tokio::spawn(async move {
        for (stream, status) in [
            (true, "422 Unprocessable Content"),
            (false, "503 Service Unavailable"),
            (true, "422 Unprocessable Content"),
            (false, "503 Service Unavailable"),
        ] {
            let request = Request::read(&listener).await;
            assert_eq!(
                String::from_utf8_lossy(&request.body).contains("name=\"stream\""),
                stream
            );
            request
                .respond_with_status(status, "text/plain", "retry failed")
                .await;
        }
    });
    for _ in 0..2 {
        let mut events = stt.open(context(), stream::iter([vec![1024]]).boxed());
        assert_eq!(
            events.try_next().await.unwrap(),
            Some(SpeechEvent::SpeechStarted)
        );
        assert!(
            matches!(events.try_next().await, Err(ModelError::Transport(msg)) if msg == "HTTP 503")
        );
        assert!(events.next().await.is_none());
    }
    server.await.unwrap();
}

type TestSocket = WebSocketStream<TcpStream>;

fn live_profile(listener: &TcpListener) -> ProfileConfig {
    let mut p = profile(listener, "gemini-live");
    p.endpoint = Some(format!("ws://{}", listener.local_addr().unwrap()));
    p
}

async fn receive(ws: &mut TestSocket) -> Value {
    let message = ws.next().await.unwrap().unwrap();
    serde_json::from_slice(&message.into_data()).unwrap()
}

async fn send(ws: &mut TestSocket, value: Value) {
    ws.send(Message::text(value.to_string())).await.unwrap();
}

async fn accept_live_connection(listener: &TcpListener) -> TcpStream {
    tokio::time::timeout(Duration::from_secs(5), listener.accept())
        .await
        .expect("expected a Live connection")
        .unwrap()
        .0
}

async fn live_server(listener: &TcpListener, tools: bool) -> TestSocket {
    let mut ws = accept_hdr_async(
        accept_live_connection(listener).await,
        |req: &WsRequest, res: WsResponse| {
            assert_eq!(
                req.uri().path(),
                "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
            );
            assert!(req.uri().query().is_none());
            assert_eq!(req.headers()["x-goog-api-key"], "live-test");
            Ok(res)
        },
    )
    .await
    .unwrap();
    let setup = receive(&mut ws).await;
    let setup = &setup["setup"];
    assert_eq!(setup["model"], "models/fixture");
    assert_eq!(
        setup["generationConfig"]["responseModalities"],
        json!(["AUDIO"])
    );
    assert!(setup["inputAudioTranscription"].is_object());
    assert!(setup["outputAudioTranscription"].is_object());
    assert_eq!(setup["tools"][0]["functionDeclarations"].is_array(), tools);
    send(&mut ws, json!({"setupComplete":{}})).await;
    ws
}

async fn reset_live_upgrade(listener: &TcpListener) {
    let mut socket = accept_live_connection(listener).await;
    // The first request byte confirms TCP connect completed before the reset.
    let mut first = [0];
    socket.read_exact(&mut first).await.unwrap();
    assert_eq!(first, *b"G");
    socket.set_zero_linger().unwrap();
    drop(socket);
}

async fn reject_live_upgrade(listener: &TcpListener, status: StatusCode) -> TcpStream {
    let mut socket = accept_live_connection(listener).await;
    let result = accept_hdr_async(&mut socket, |req: &WsRequest, _: WsResponse| {
        assert_eq!(req.headers()["x-goog-api-key"], "live-test");
        let mut response = ErrorResponse::new(Some("private-response-body live-test".into()));
        *response.status_mut() = status;
        response.headers_mut().insert(
            "location",
            "https://example.invalid/upgrade?key=live-test"
                .parse()
                .unwrap(),
        );
        Err(response)
    })
    .await;
    assert!(matches!(result, Err(WsError::Http(_))));
    socket
}

async fn assert_no_live_connection(listener: &TcpListener) {
    assert!(
        tokio::time::timeout(Duration::from_millis(50), listener.accept())
            .await
            .is_err(),
        "unexpected additional Live connection"
    );
}

fn assert_live_transport_error(error: ModelError, expected: &str) {
    let ModelError::Transport(message) = error else {
        panic!("expected a transport error, got {error:?}");
    };
    assert_eq!(message, expected);
}

async fn assert_live_upgrade_recovers(
    listener: &TcpListener,
    first_attempt: impl Future<Output = ()>,
) {
    let live = brain::build(&live_profile(listener), Some("live-test")).unwrap();
    let server = async {
        first_attempt.await;
        let mut ws = live_server(listener, true).await;
        // live_server reads the setup frame. The next frame must be input.
        assert_eq!(
            receive(&mut ws).await,
            json!({"realtimeInput":{"text":"go"}})
        );
        send(&mut ws, json!({"serverContent":{"turnComplete":true}})).await;
        assert!(matches!(
            ws.next().await.unwrap().unwrap(),
            Message::Close(_)
        ));
    };
    let (events, ()) = tokio::join!(run(&*live, vec![BrainInput::Text("go".into())]), server);
    assert_eq!(events, [BrainEvent::Finished]);
    assert_no_live_connection(listener).await;
}

#[tokio::test]
async fn gemini_live_retries_a_pre_open_reset_and_sends_setup_once() {
    let listener = bind().await;
    assert_live_upgrade_recovers(&listener, reset_live_upgrade(&listener)).await;
}

#[tokio::test]
async fn gemini_live_retries_an_http_503_upgrade() {
    let listener = bind().await;
    assert_live_upgrade_recovers(&listener, async {
        drop(reject_live_upgrade(&listener, StatusCode::SERVICE_UNAVAILABLE).await);
    })
    .await;
}

#[tokio::test]
async fn gemini_live_shares_one_retry_between_http_503_and_reset() {
    let listener = bind().await;
    let live = brain::build(&live_profile(&listener), Some("live-test")).unwrap();
    let client = tokio::spawn(
        live.open(context(), stream::pending().boxed())
            .try_collect::<Vec<_>>(),
    );
    drop(reject_live_upgrade(&listener, StatusCode::SERVICE_UNAVAILABLE).await);
    reset_live_upgrade(&listener).await;
    assert_live_transport_error(
        client.await.unwrap().unwrap_err(),
        "WebSocket connection was reset before handshake completed",
    );
    assert_no_live_connection(&listener).await;
}

#[tokio::test]
async fn gemini_live_cancellation_during_backoff_prevents_a_second_connection() {
    let listener = bind().await;
    let live = brain::build(&live_profile(&listener), Some("live-test")).unwrap();
    let ctx = context();
    let cancel = ctx.cancellation_token.clone();
    let client = tokio::spawn(
        live.open(ctx, stream::pending().boxed())
            .try_collect::<Vec<_>>(),
    );
    let mut rejected = reject_live_upgrade(&listener, StatusCode::SERVICE_UNAVAILABLE).await;
    // EOF confirms the client has processed the rejection and released the first socket.
    assert_eq!(rejected.read(&mut [0]).await.unwrap(), 0);
    cancel.cancel();
    assert!(matches!(client.await.unwrap(), Err(ModelError::Cancelled)));
    assert!(
        tokio::time::timeout(Duration::from_millis(500), listener.accept())
            .await
            .is_err(),
        "unexpected additional Live connection"
    );
}

#[tokio::test]
async fn gemini_live_does_not_retry_a_disconnect_after_setup_complete() {
    let listener = bind().await;
    let live = brain::build(&live_profile(&listener), Some("live-test")).unwrap();
    let input = stream::iter([BrainInput::Text("go".into())]).boxed();
    let client = tokio::spawn(live.open(context(), input).try_collect::<Vec<_>>());
    let mut ws = live_server(&listener, true).await;
    assert_eq!(
        receive(&mut ws).await,
        json!({"realtimeInput":{"text":"go"}})
    );
    drop(ws);
    assert_live_transport_error(
        client.await.unwrap().unwrap_err(),
        "WebSocket connection failed",
    );
    assert_no_live_connection(&listener).await;
}

#[tokio::test]
async fn gemini_live_reports_http_401_without_retry_or_private_details() {
    let listener = bind().await;
    let live = brain::build(&live_profile(&listener), Some("live-test")).unwrap();
    let client = tokio::spawn(
        live.open(context(), stream::pending().boxed())
            .try_collect::<Vec<_>>(),
    );
    drop(reject_live_upgrade(&listener, StatusCode::UNAUTHORIZED).await);
    assert_live_transport_error(
        client.await.unwrap().unwrap_err(),
        "WebSocket handshake rejected (HTTP 401). Check your API key.",
    );
    assert_no_live_connection(&listener).await;
}

#[tokio::test]
async fn gemini_live_reports_dns_failure_without_private_details() {
    let profile = ProfileConfig {
        adapter: "gemini-live".into(),
        model: None,
        api_key_env: None,
        endpoint: Some("wss://nonexistent.invalid.".into()),
        thinking: None,
        reasoning_effort: None,
        voice: None,
    };
    let live = brain::build(&profile, Some("live-test")).unwrap();
    let ctx = Ctx {
        deadline: Instant::now() + Duration::from_secs(30),
        ..context()
    };
    let error = live
        .open(ctx, stream::pending().boxed())
        .try_next()
        .await
        .unwrap_err();
    assert_live_transport_error(error, "DNS lookup failed for WebSocket endpoint");
}

fn audio_part(samples: &[i16]) -> Value {
    let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    json!({"inlineData":{"mimeType":"audio/pcm;rate=24000","data":STANDARD.encode(bytes)}})
}

#[tokio::test]
async fn gemini_duplex_pcm_transcripts_and_tool_round_trip() {
    let listener = bind().await;
    let live = brain::build(&live_profile(&listener), Some("live-test")).unwrap();
    let (tx, rx) = unbounded();
    let server = tokio::spawn(async move {
        let mut ws = live_server(&listener, true).await;
        assert_eq!(receive(&mut ws).await["realtimeInput"]["text"], "go");
        let upload = receive(&mut ws).await;
        let audio = &upload["realtimeInput"]["audio"];
        assert_eq!(audio["mimeType"], "audio/pcm;rate=16000");
        assert_eq!(
            STANDARD.decode(audio["data"].as_str().unwrap()).unwrap(),
            [1, 0, 0, 128, 255, 127]
        );
        send(&mut ws,json!({"serverContent":{"modelTurn":{"parts":[audio_part(&[-1200,1200])]},"outputTranscription":{"text":"working"}}})).await;
        send(&mut ws,json!({"toolCall":{"functionCalls":[{"name":"text","id":"live-1","args":{"text":"hello"}}]}})).await;
        let answer = receive(&mut ws).await;
        let result = &answer["toolResponse"]["functionResponses"][0];
        assert_eq!(result["id"], "live-1");
        assert_eq!(result["name"], "text");
        assert_eq!(result["response"]["result"]["status"], "failed");
        assert_eq!(
            receive(&mut ws).await["realtimeInput"]["audioStreamEnd"],
            true
        );
        send(&mut ws, json!({"serverContent":{"turnComplete":true}})).await;
        ws.close(None).await.unwrap();
    });
    tx.unbounded_send(BrainInput::Text("go".into())).unwrap();
    tx.unbounded_send(BrainInput::Audio(vec![1, i16::MIN, i16::MAX]))
        .unwrap();
    let mut out = live.open(context(), rx.boxed());
    assert_eq!(
        out.try_next().await.unwrap(),
        Some(BrainEvent::Audio(vec![-1200, 1200]))
    );
    assert_eq!(
        out.try_next().await.unwrap(),
        Some(BrainEvent::TextDelta("working".into()))
    );
    let Some(BrainEvent::Update { envelope, update }) = out.try_next().await.unwrap() else {
        panic!()
    };
    assert_eq!(envelope.command_id, "live-1");
    assert_eq!(envelope.generation_id, 7);
    assert_eq!(update, Update::Ready(Action::Text("hello".into())));
    tx.unbounded_send(tool_result("live-1")).unwrap();
    drop(tx);
    assert_eq!(
        out.try_collect::<Vec<_>>().await.unwrap(),
        [BrainEvent::Finished]
    );
    server.await.unwrap();
}

#[tokio::test]
async fn gemini_samples_30_fps_at_one_jpeg_per_second_without_throttling_audio() {
    let listener = bind().await;
    let live = brain::build(&live_profile(&listener), Some("live-test")).unwrap();
    let (tx, rx) = unbounded();
    let client = tokio::spawn(live.open(context(), rx.boxed()).try_collect::<Vec<_>>());
    let mut ws = live_server(&listener, true).await;
    tokio::time::pause();
    // Keep auto-advance inhibited while waiting on loopback WebSocket I/O so
    // paused time advances only on explicit `tokio::time::advance` calls.
    let (hold_tx, hold_rx) = std::sync::mpsc::sync_channel::<()>(0);
    let hold = tokio::task::spawn_blocking(move || {
        let _ = hold_rx.recv_timeout(Duration::from_secs(30));
    });
    let mut frames = Vec::new();
    for index in 0..=60u64 {
        if index > 0 {
            let ns = index * 1_000_000_000 / 30 - (index - 1) * 1_000_000_000 / 30;
            tokio::time::advance(Duration::from_nanos(ns)).await;
        }
        tx.unbounded_send(frame(index, 12, 8)).unwrap();
        if index.is_multiple_of(30) {
            let video = receive(&mut ws).await;
            let video = &video["realtimeInput"]["video"];
            assert_eq!(video["mimeType"], "image/jpeg");
            let data = STANDARD.decode(video["data"].as_str().unwrap()).unwrap();
            assert_eq!(
                image::guess_format(&data).unwrap(),
                image::ImageFormat::Jpeg
            );
            frames.push(Instant::now());
        }
        // An audio packet marks the end of each capture interval. No extra
        // video packet may precede it, nor may the limiter defer it to a tick.
        let now = Instant::now();
        tx.unbounded_send(BrainInput::Audio(vec![index as i16, 9]))
            .unwrap();
        assert_eq!(
            receive(&mut ws).await["realtimeInput"]["audio"]["mimeType"],
            "audio/pcm;rate=16000"
        );
        assert_eq!(Instant::now(), now);
    }
    assert_eq!(frames.len(), 3);
    assert!(
        frames
            .windows(2)
            .all(|pair| pair[1] - pair[0] >= Duration::from_secs(1))
    );
    drop(tx);
    assert_eq!(
        receive(&mut ws).await["realtimeInput"]["audioStreamEnd"],
        true
    );
    send(&mut ws, json!({"serverContent":{"turnComplete":true}})).await;
    drop(hold_tx);
    hold.await.unwrap();
    tokio::time::resume();
    assert_eq!(client.await.unwrap().unwrap(), [BrainEvent::Finished]);
}

#[tokio::test]
async fn live_speech_filters_speaker_leakage_but_allows_real_barge_in_during_playback() {
    let listener = bind().await;
    let stt = speech::build(&live_profile(&listener), Some("live-test")).unwrap();
    let (tx, rx) = unbounded();
    let server = tokio::spawn(async move {
        let mut ws = live_server(&listener, false).await;
        send(
            &mut ws,
            json!({"serverContent":{"modelTurn":{"parts":[audio_part(&vec![3000;24000])]}}}),
        )
        .await;
        send(
            &mut ws,
            json!({"serverContent":{"inputTranscription":{"text":"echo"},"interrupted":true}}),
        )
        .await;
        send(
            &mut ws,
            json!({"serverContent":{"modelTurn":{"parts":[audio_part(&[3000])]}}}),
        )
        .await;
        let input = receive(&mut ws).await;
        let audio = &input["realtimeInput"]["audio"];
        let bytes = STANDARD.decode(audio["data"].as_str().unwrap()).unwrap();
        assert_eq!(bytes, 12000_i16.to_le_bytes().repeat(320));
        send(
            &mut ws,
            json!({"serverContent":{"interrupted":true,"inputTranscription":{"text":"stop"}}}),
        )
        .await;
        send(
            &mut ws,
            json!({"serverContent":{"inputTranscription":{"text":" now"},"turnComplete":true}}),
        )
        .await;
        ws.close(None).await.unwrap();
    });
    let mut out = stt.open(context(), rx.boxed());
    assert!(matches!(out.try_next().await.unwrap(),Some(SpeechEvent::Audio(v)) if v.len()==24000));
    assert_eq!(
        out.try_next().await.unwrap(),
        Some(SpeechEvent::Audio(vec![3000]))
    );
    tx.unbounded_send(vec![900; 320]).unwrap(); // attenuated speaker signal
    tx.unbounded_send(vec![12000; 320]).unwrap(); // user's voice above the playback floor
    let events = out.try_collect::<Vec<_>>().await.unwrap();
    assert_eq!(
        events,
        [
            SpeechEvent::SpeechStarted,
            SpeechEvent::Partial("stop".into()),
            SpeechEvent::Partial("stop now".into()),
            SpeechEvent::Final("stop now".into()),
            SpeechEvent::SpeechEnded
        ]
    );
    server.await.unwrap();
}

#[tokio::test]
async fn live_brain_accepts_one_genuine_interruption_and_rejects_invalid_pcm() {
    let listener = bind().await;
    let live = brain::build(&live_profile(&listener), Some("live-test")).unwrap();
    let (tx, rx) = unbounded();
    let server = tokio::spawn(async move {
        let mut ws = live_server(&listener, true).await;
        send(
            &mut ws,
            json!({"serverContent":{"modelTurn":{"parts":[audio_part(&vec![1000;12000])]}}}),
        )
        .await;
        send(
            &mut ws,
            json!({"serverContent":{"interrupted":true,"inputTranscription":{"text":"echo"}}}),
        )
        .await;
        send(
            &mut ws,
            json!({"serverContent":{"outputTranscription":{"text":"still playing"}}}),
        )
        .await;
        let _ = receive(&mut ws).await;
        send(
            &mut ws,
            json!({"serverContent":{"interrupted":true,"inputTranscription":{"text":"wait"}}}),
        )
        .await;
        send(&mut ws,json!({"serverContent":{"modelTurn":{"parts":[{"inlineData":{"mimeType":"audio/pcm;rate=24000","data":"AQ=="}}]}}})).await;
    });
    let mut out = live.open(context(), rx.boxed());
    assert!(matches!(
        out.try_next().await.unwrap(),
        Some(BrainEvent::Audio(_))
    ));
    assert_eq!(
        out.try_next().await.unwrap(),
        Some(BrainEvent::TextDelta("still playing".into()))
    );
    tx.unbounded_send(BrainInput::Audio(vec![12000; 320]))
        .unwrap();
    assert_eq!(out.try_next().await.unwrap(), Some(BrainEvent::Interrupted));
    assert!(matches!(out.try_next().await, Err(ModelError::Protocol(_))));
    server.await.unwrap();
}

#[tokio::test]
async fn live_flushes_an_in_flight_jpeg_before_audio_end_and_binds_actions_to_sent_frame() {
    let listener = bind().await;
    let live = brain::build(&live_profile(&listener), Some("live-test")).unwrap();
    let server = tokio::spawn(async move {
        let mut ws = live_server(&listener, true).await;
        let audio = receive(&mut ws).await;
        assert!(audio["realtimeInput"]["audio"].is_object());
        let frame = receive(&mut ws).await;
        assert_eq!(frame["realtimeInput"]["video"]["mimeType"], "image/jpeg");
        assert_eq!(
            receive(&mut ws).await["realtimeInput"]["audioStreamEnd"],
            true
        );
        send(
            &mut ws,
            json!({"toolCall":{"functionCalls":[{"id":"pending","name":"inspect","args":{}}]}}),
        )
        .await;
        send(&mut ws, json!({"toolCallCancellation":{"ids":["pending"]}})).await;
        send(&mut ws, json!({"serverContent":{"turnComplete":true}})).await;
    });
    let events = run(
        &*live,
        vec![
            BrainInput::Audio(vec![55]),
            frame(71, 600, 450),
            frame(72, 8, 8),
        ],
    )
    .await;
    assert!(
        matches!(&events[0],BrainEvent::Update{envelope,update:Update::Ready(Action::Inspect{..})} if envelope.observation_id == Some(71) && envelope.scene_revision == 13)
    );
    assert!(
        matches!(&events[1],BrainEvent::Update{envelope,update:Update::Cancelled(_)} if envelope.command_id=="pending" && envelope.seq==2)
    );
    assert_eq!(events[2], BrainEvent::Finished);
    server.await.unwrap();
}

#[tokio::test]
async fn live_barge_in_starts_a_distinct_utterance_before_earlier_turn_complete() {
    let listener = bind().await;
    let stt = speech::build(&live_profile(&listener), Some("live-test")).unwrap();
    let (tx, rx) = unbounded();
    let server = tokio::spawn(async move {
        let mut ws = live_server(&listener, false).await;
        let _ = receive(&mut ws).await;
        send(
            &mut ws,
            json!({"serverContent":{"inputTranscription":{"text":"first"}}}),
        )
        .await;
        send(
            &mut ws,
            json!({"serverContent":{"modelTurn":{"parts":[audio_part(&vec![1500;12000])]}}}),
        )
        .await;
        let _ = receive(&mut ws).await;
        send(
            &mut ws,
            json!({"serverContent":{"interrupted":true,"inputTranscription":{"text":"stop"}}}),
        )
        .await;
        send(&mut ws, json!({"serverContent":{"turnComplete":true}})).await;
        ws.close(None).await.unwrap();
    });
    tx.unbounded_send(vec![12000; 320]).unwrap();
    let mut out = stt.open(context(), rx.boxed());
    let mut transcript = Vec::new();
    while let Some(event) = out.try_next().await.unwrap() {
        if let SpeechEvent::Audio(_) = event {
            tx.unbounded_send(vec![12000; 320]).unwrap();
        } else {
            transcript.push(event);
        }
    }
    assert_eq!(
        transcript,
        [
            SpeechEvent::SpeechStarted,
            SpeechEvent::Partial("first".into()),
            SpeechEvent::Final("first".into()),
            SpeechEvent::SpeechEnded,
            SpeechEvent::BargeIn,
            SpeechEvent::Partial("stop".into()),
            SpeechEvent::Final("stop".into()),
            SpeechEvent::SpeechEnded
        ]
    );
    server.await.unwrap();
}

#[tokio::test]
async fn deepseek_advances_scene_only_with_accepted_screens_and_sees_tool_result_screens() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener, "deepseek-chat"), Some("private-token")).unwrap();
    let server = tokio::spawn(async move {
        let first = Request::read(&listener).await;
        first.chat(&[json!({"content":"ready"})], "stop").await;
        let mut failed = Request::read(&listener).await;
        failed.stream.write_all(b"HTTP/1.1 400 Bad request\r\nContent-Length: 13\r\nConnection: close\r\n\r\nprivate-token").await.unwrap();
        let retry = Request::read(&listener).await;
        assert_eq!(retry.json()["messages"].as_array().unwrap().len(), 3);
        retry.chat(&[json!({"tool_calls":[{"index":0,"id":"retry","function":{"name":"inspect","arguments":"{}"}}]})],"tool_calls").await;
        let follow = Request::read(&listener).await;
        let message = &follow.json()["messages"][4];
        assert_eq!(message["role"], "tool");
        assert_eq!(message["tool_call_id"], "retry");
        assert_eq!(message["content"][1]["image_url"]["detail"], "low");
        follow.chat(&[json!({"tool_calls":[{"index":0,"id":"finish","function":{"name":"stop","arguments":"{}"}}]})],"tool_calls").await;
    });
    run(
        &*model,
        vec![frame(33, 8, 8), BrainInput::Text("first".into())],
    )
    .await;
    let failure = model
        .open(
            context(),
            stream::iter([frame(34, 8, 8), BrainInput::Text("second".into())]).boxed(),
        )
        .try_next()
        .await
        .unwrap_err();
    assert!(format!("{failure}").contains("400"));
    assert!(!format!("{failure:?}").contains("private-token"));
    let retry = run(&*model, vec![BrainInput::Text("try again".into())]).await;
    assert!(
        matches!(&retry[0],BrainEvent::Update{envelope,..} if envelope.observation_id==Some(33))
    );
    let follow = run(&*model, vec![frame(35, 8, 8), tool_result("retry")]).await;
    assert!(
        matches!(&follow[0],BrainEvent::Update{envelope,..} if envelope.observation_id==Some(35))
    );
    server.await.unwrap();
}

#[tokio::test]
async fn deepseek_prunes_tool_images_without_losing_reasoning_or_call_ids() {
    let listener = bind().await;
    let mut p = profile(&listener, "deepseek-chat");
    p.thinking = Some(true);
    let model = brain::build(&p, Some("test")).unwrap();
    let server = tokio::spawn(async move {
        let mut call = chat_tool("look", "inspect", "{}");
        call["reasoning_content"] = json!("inspect first");
        Request::read(&listener)
            .await
            .chat(&[call], "tool_calls")
            .await;

        let result = Request::read(&listener).await;
        let content = &result.json()["messages"][2]["content"];
        assert_eq!(content[1]["type"], "image_url");
        let reply = [json!({"reasoning_content":"checked","content":"ok"})];
        result.chat(&reply, "stop").await;

        let next = Request::read(&listener).await;
        let messages = &next.json()["messages"];
        assert_eq!(messages[1]["reasoning_content"], "inspect first");
        assert_eq!(
            messages[2],
            json!({"role":"tool","tool_call_id":"look","content":content[0]["text"]})
        );
        assert_eq!(messages[3]["reasoning_content"], "checked");
        assert_eq!(messages[4]["content"][1]["type"], "image_url");
        next.chat(&reply, "stop").await;
    });
    run(
        &*model,
        vec![
            frame(0, 8, 8),
            BrainInput::Text("inspect".into()),
            frame(1, 8, 8),
            tool_result("look"),
            frame(2, 9, 8),
            BrainInput::Text("again".into()),
        ],
    )
    .await;
    server.await.unwrap();
}

#[tokio::test]
async fn deepseek_prunes_only_after_a_valid_reply_and_preserves_reasoning() {
    let listener = bind().await;
    let mut p = profile(&listener, "deepseek-chat");
    p.thinking = Some(true);
    let model = brain::build(&p, Some("test")).unwrap();
    let server = tokio::spawn(async move {
        let first = Request::read(&listener).await;
        assert_eq!(
            first.json()["messages"][0]["content"][1]["type"],
            "image_url"
        );
        let reply = [json!({"reasoning_content":"  plan\n","content":"ok"})];
        let assistant = json!({"role":"assistant","reasoning_content":"  plan\n","content":"ok"});
        first.chat(&reply, "stop").await;

        let second = Request::read(&listener).await;
        let body = second.json();
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages[0], json!({"role":"user","content":"first"}));
        assert_eq!(messages[1], assistant);
        assert_eq!(messages[2]["content"][1]["type"], "image_url");
        let mut committed = messages.clone();
        committed.push(assistant.clone());
        second.chat(&reply, "stop").await;

        for http_error in [true, false] {
            let mut rejected = Request::read(&listener).await;
            let body = rejected.json();
            let messages = body["messages"].as_array().unwrap();
            let mut pruned = committed.clone();
            pruned[2]["content"] = json!("second");
            assert_eq!(messages[..committed.len()], pruned);
            assert_eq!(messages[committed.len()]["content"][1]["type"], "image_url");
            if http_error {
                rejected
                    .stream
                    .write_all(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    .await
                    .unwrap();
            } else {
                let mut invalid = chat_tool("bad", "annotate", r#"{"shapes":[]}"#);
                invalid["reasoning_content"] = json!("discarded");
                rejected.chat(&[invalid], "tool_calls").await;
            }

            let retry = Request::read(&listener).await;
            committed.push(json!({"role":"user","content":"retry"}));
            assert_eq!(retry.json()["messages"], json!(committed));
            retry.chat(&reply, "stop").await;
            committed.push(assistant.clone());
        }
    });
    run(
        &*model,
        vec![
            frame(1, 8, 8),
            BrainInput::Text("first".into()),
            frame(2, 9, 8),
            BrainInput::Text("second".into()),
        ],
    )
    .await;
    for (id, http_error) in [(3, true), (4, false)] {
        let failure = model
            .open(
                context(),
                stream::iter([frame(id, 10, 8), BrainInput::Text("replace".into())]).boxed(),
            )
            .try_next()
            .await
            .unwrap_err();
        match failure {
            ModelError::Transport(message) if http_error => assert_eq!(message, "HTTP 400"),
            ModelError::Protocol(_) if !http_error => {}
            other => panic!("unexpected reply error: {other:?}"),
        }
        run(&*model, vec![BrainInput::Text("retry".into())]).await;
    }
    server.await.unwrap();
}

#[tokio::test]
async fn websocket_provider_close_code_is_reported_without_private_reason() {
    use tokio_tungstenite::tungstenite::protocol::{CloseFrame, frame::coding::CloseCode};
    let listener = bind().await;
    let live = brain::build(&live_profile(&listener), Some("live-test")).unwrap();
    let server = tokio::spawn(async move {
        let mut ws = live_server(&listener, true).await;
        ws.close(Some(CloseFrame {
            code: CloseCode::Policy,
            reason: "private-error-detail".into(),
        }))
        .await
        .unwrap();
    });
    let mut output = live.open(context(), stream::pending().boxed());
    let error = output.try_next().await.unwrap_err();
    assert!(error.to_string().contains("1008"));
    assert!(!format!("{error:?}").contains("private-error-detail"));
    server.await.unwrap();
}

#[tokio::test]
async fn live_cancellation_keeps_the_original_scene_after_new_video() {
    let listener = bind().await;
    let live = brain::build(&live_profile(&listener), Some("live-test")).unwrap();
    let (tx, rx) = unbounded();
    let (notify, mut results) = unbounded();
    let client = tokio::spawn(live.open(context(), rx.boxed()).for_each(move |event| {
        notify.unbounded_send(event.unwrap()).unwrap();
        futures::future::ready(())
    }));
    let mut ws = live_server(&listener, true).await;
    tx.unbounded_send(frame(10, 4, 4)).unwrap();
    assert!(receive(&mut ws).await["realtimeInput"]["video"].is_object());
    send(
        &mut ws,
        json!({"toolCall":{"functionCalls":[{"id":"first","name":"inspect","args":{}}]}}),
    )
    .await;
    let Some(BrainEvent::Update {
        envelope: first, ..
    }) = results.next().await
    else {
        panic!()
    };
    assert_eq!(first.observation_id, Some(10));
    tokio::time::pause();
    tokio::time::advance(Duration::from_secs(1)).await;
    tokio::time::resume();
    let mut next = frame(11, 4, 4);
    if let BrainInput::Observation { scene_revision, .. } = &mut next {
        *scene_revision = 14;
    }
    tx.unbounded_send(next).unwrap();
    assert!(receive(&mut ws).await["realtimeInput"]["video"].is_object());
    send(&mut ws, json!({"toolCallCancellation":{"ids":["first"]}})).await;
    let Some(BrainEvent::Update {
        envelope: cancel,
        update: Update::Cancelled(_),
    }) = results.next().await
    else {
        panic!()
    };
    assert_eq!(cancel.observation_id, Some(10));
    assert_eq!(cancel.scene_revision, 13);
    assert_eq!(cancel.seq, first.seq + 1);
    ws.close(None).await.unwrap();
    client.await.unwrap();
}

#[tokio::test]
async fn rejects_invalid_desktop_coordinates_and_zero_clicks_before_ready() {
    for args in [
        json!({"target":{"point":{"x":1.1,"y":0.1}}}),
        json!({"target":{"query":"confirm"},"count":0}),
    ] {
        let listener = bind().await;
        let model = brain::build(&profile(&listener, "openai-compat"), None).unwrap();
        let server = tokio::spawn(async move {
            let req = Request::read(&listener).await;
            req.chat(&[json!({"tool_calls":[{"index":0,"id":"a","function":{"name":"click","arguments":args.to_string()}}]})],"tool_calls").await;
        });
        let mut events = model.open(
            context(),
            stream::iter([BrainInput::Text("click".into())]).boxed(),
        );
        assert!(matches!(
            events.try_next().await,
            Err(ModelError::Protocol(_))
        ));
        server.await.unwrap();
    }
}

#[tokio::test]
async fn desktop_tools_map_annotations_and_semantic_intents_without_executing_them() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener, "openai-compat"), None).unwrap();
    let server = tokio::spawn(async move {
        let request = Request::read(&listener).await;
        let body = request.json();
        let functions = body["tools"].as_array().unwrap();
        for name in [
            "semantic_action",
            "label",
            "circle",
            "box",
            "arrow",
            "clear",
        ] {
            assert!(functions.iter().any(|t| t["function"]["name"] == name));
        }
        let calls = [
            ("semantic_action",json!({"intent":"focus_window","target":"Files","expected_effect":"focused"})),
            ("label",json!({"at":{"x":0.7,"y":0.4},"text":"Here"})),
            ("clear",json!({})),
        ].into_iter().enumerate().map(|(index,(name,args))| {
            json!({"index":index,"id":index.to_string(),"function":{"name":name,"arguments":args.to_string()}})
        }).collect::<Vec<_>>();
        request
            .chat(&[json!({"tool_calls":calls})], "tool_calls")
            .await;
    });
    let events = run(&*model, vec![BrainInput::Text("show me".into())]).await;
    assert!(
        matches!(&events[0],BrainEvent::Update{update:Update::SemanticAction{intent,..},..} if intent=="focus_window")
    );
    assert!(
        matches!(&events[1],BrainEvent::Update{update:Update::Ready(Action::Label{text,..}),..} if text=="Here")
    );
    assert!(matches!(
        &events[2],
        BrainEvent::Update {
            update: Update::Ready(Action::Clear),
            ..
        }
    ));
    server.await.unwrap();
}

#[tokio::test]
async fn annotate_emits_one_scene_delta_at_the_observation_revision() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener, "openai-compat"), None).unwrap();
    let a = NormPoint { x: 0.0, y: 0.5 };
    let b = NormPoint { x: 1.0, y: 0.75 };
    let bounds = Rect {
        x: -20,
        y: 10,
        width: 50,
        height: 30,
    };
    let server = tokio::spawn(async move {
        let req = Request::read(&listener).await;
        let body = req.json();
        let declaration = body["tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|tool| tool["function"]["name"] == "annotate")
            .unwrap();
        let parameters = &declaration["function"]["parameters"];
        assert_eq!(parameters["required"], json!(["shapes"]));
        assert_eq!(parameters["properties"]["shapes"]["type"], "array");
        let shapes = &parameters["properties"]["shapes"];
        assert_eq!(
            shapes["items"]["properties"]["circle"]["properties"]["radius_px"],
            json!({"type":"number"})
        );
        let mut arguments = json!({"shapes":[
            {"circle":{"center":a,"radius_px":0.5}},
            {"box":{"bounds":bounds}},
            {"arrow":{"from":a,"to":b}}
        ]});
        arguments["shapes"]
            .as_array_mut()
            .unwrap()
            .resize(16, json!({"label":{"at":b,"text":"Here"}}));
        req.chat(
            &[chat_tool("draw", "annotate", &arguments.to_string())],
            "tool_calls",
        )
        .await;
    });
    let events = run(
        &*model,
        vec![frame(42, 8, 8), BrainInput::Text("show me".into())],
    )
    .await;
    let [BrainEvent::Update { envelope, update }] = events.as_slice() else {
        panic!("expected one annotation update: {events:?}");
    };
    assert_eq!(envelope.command_id, "draw");
    assert_eq!(envelope.observation_id, Some(42));
    assert_eq!(envelope.scene_revision, 13);
    let mut changes = vec![
        OverlayShape::Circle {
            center: a,
            radius_px: 0.5,
        },
        OverlayShape::Box { bounds },
        OverlayShape::Arrow { from: a, to: b },
    ];
    changes.resize(
        16,
        OverlayShape::Label {
            at: b,
            text: "Here".into(),
        },
    );
    assert_eq!(
        *update,
        Update::SceneDelta {
            base_revision: envelope.scene_revision,
            changes,
        }
    );
    server.await.unwrap();
}

#[tokio::test]
async fn annotate_rejects_invalid_shape_batches() {
    let label = json!({"label":{"at":{"x":0.5,"y":0.5},"text":"Here"}});
    let cases = [
        ("empty", json!({"shapes":[]}).to_string()),
        (
            "oversized",
            json!({"shapes":vec![label.clone(); 17]}).to_string(),
        ),
        (
            "out of bounds",
            json!({"shapes":[label,{"arrow":{"from":{"x":0,"y":0},"to":{"x":1.1,"y":1}}}]})
                .to_string(),
        ),
        (
            "non-finite radius",
            r#"{"shapes":[{"circle":{"center":{"x":0,"y":0},"radius_px":1e400}}]}"#.into(),
        ),
    ];
    for (case, arguments) in cases {
        let listener = bind().await;
        let model = brain::build(&profile(&listener, "openai-compat"), None).unwrap();
        let server = tokio::spawn(async move {
            Request::read(&listener)
                .await
                .chat(&[chat_tool("draw", "annotate", &arguments)], "tool_calls")
                .await;
        });
        let mut events = model.open(
            context(),
            stream::iter([BrainInput::Text("show me".into())]).boxed(),
        );
        assert!(
            matches!(events.try_next().await, Err(ModelError::Protocol(_))),
            "{case}"
        );
        assert!(events.next().await.is_none(), "{case}");
        server.await.unwrap();
    }
}

#[tokio::test]
async fn sessions_and_takeovers_never_replay_unanswered_tools() {
    let listener = bind().await;
    let mut profile = profile(&listener, "deepseek-chat");
    profile.thinking = Some(true);
    profile.reasoning_effort = Some("high".into());
    let brain = brain::build(&profile, Some("test")).unwrap();
    let server = tokio::spawn(async move {
        let req = Request::read(&listener).await;
        assert_eq!(req.json()["reasoning_effort"], "high");
        req.chat(
            &[json!({"reasoning_content":"saved","content":"answer"})],
            "stop",
        )
        .await;
        Request::read(&listener).await.chat(&[json!({
            "reasoning_content":"pending", "tool_calls":[{"index":0,"id":"one","function":{"name":"inspect","arguments":"{}"}}]
        })],"tool_calls").await;
        let other = Request::read(&listener).await;
        assert_eq!(
            other.json()["messages"],
            json!([{"role":"user","content":"other"}])
        );
        other
            .chat(
                &[json!({"reasoning_content":"other","content":"yes"})],
                "stop",
            )
            .await;
        let takeover = Request::read(&listener).await;
        let messages = &takeover.json()["messages"];
        assert_eq!(messages.as_array().unwrap().len(), 3);
        assert_eq!(messages[1]["reasoning_content"], "saved");
        assert_eq!(messages[2]["content"], "resume");
        assert!(!messages.to_string().contains("pending"));
        takeover
            .chat(
                &[json!({"reasoning_content":"last","content":"ok"})],
                "stop",
            )
            .await;
    });
    let _ = run(
        &*brain,
        vec![
            BrainInput::Text("first".into()),
            BrainInput::Text("request".into()),
        ],
    )
    .await;
    let input = |text: &str| stream::iter([BrainInput::Text(text.into())]).boxed();
    let mut other = context();
    other.session_id = "other".into();
    let _ = brain
        .open(other, input("other"))
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let mut resumed = context();
    resumed.generation_id += 1;
    let _ = brain
        .open(resumed, input("resume"))
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let mut late = brain.open(context(), stream::iter([tool_result("one")]).boxed());
    assert!(matches!(late.try_next().await, Err(ModelError::Cancelled)));
    server.await.unwrap();
}

#[tokio::test]
async fn cancelling_a_stalled_response_releases_the_session_for_the_next_generation() {
    let listener = bind().await;
    let brain = brain::build(&profile(&listener, "openai-compat"), None).unwrap();
    let ctx = context();
    let cancel = ctx.cancellation_token.clone();
    let server = tokio::spawn(async move {
        let stalled = Request::read(&listener).await;
        cancel.cancel();
        let next = Request::read(&listener).await;
        assert_eq!(
            next.json()["messages"],
            json!([{"role":"user","content":"next"}])
        );
        next.chat(&[json!({"content":"ok"})], "stop").await;
        drop(stalled);
    });
    let mut stalled = brain.open(
        ctx,
        stream::iter([BrainInput::Text("stalled".into())]).boxed(),
    );
    assert!(matches!(
        stalled.try_next().await,
        Err(ModelError::Cancelled)
    ));
    let mut next = context();
    next.generation_id += 1;
    let events = brain
        .open(
            next,
            stream::iter([BrainInput::Text("next".into())]).boxed(),
        )
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(
        events,
        [BrainEvent::TextDelta("ok".into()), BrainEvent::Finished]
    );
    server.await.unwrap();
}

#[tokio::test]
async fn whisper_flushes_at_a_pause_without_waiting_for_microphone_eof() {
    let listener = bind().await;
    let mut p = profile(&listener, "openai-stt");
    p.model = Some("whisper-1".into());
    let stt = speech::build(&p, Some("test")).unwrap();
    let server = tokio::spawn(async move {
        let request = Request::read(&listener).await;
        assert!(!String::from_utf8_lossy(&request.body).contains("name=\"stream\""));
        let start = request.body.windows(4).position(|b| b == b"RIFF").unwrap() + 44;
        assert_eq!(&request.body[start..start + 6], &[1, 0, 2, 0, 0, 4]);
        request
            .respond("application/json", r#"{"text":"first phrase"}"#)
            .await;
    });
    let pcm = stream::iter([vec![0; 320], vec![1, 2, 1024], vec![0; 6400]])
        .chain(stream::pending())
        .boxed();
    let out = stt
        .open(context(), pcm)
        .take(3)
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(
        out,
        [
            SpeechEvent::SpeechStarted,
            SpeechEvent::Final("first phrase".into()),
            SpeechEvent::SpeechEnded
        ]
    );
    server.await.unwrap();
}

#[tokio::test]
async fn tool_actions_require_a_completion_marker_not_just_a_broken_stream() {
    for marker in ["", "data: [DONE]\n\n"] {
        let listener = bind().await;
        let brain = brain::build(&profile(&listener, "openai-compat"), None).unwrap();
        let server = tokio::spawn(async move {
            let req = Request::read(&listener).await;
            let data = json!({"choices":[{"delta":{"tool_calls":[{
                "id":"last","index":0,"function":{"name":"inspect","arguments":"{}"}
            }]}}]});
            req.respond("text/event-stream", &format!("data: {data}\n\n{marker}"))
                .await;
        });
        let mut events = brain.open(
            context(),
            stream::iter([BrainInput::Text("inspect".into())]).boxed(),
        );
        let event = events.try_next().await;
        if marker.is_empty() {
            assert!(matches!(event, Err(ModelError::Protocol(_))));
        } else {
            assert!(matches!(
                event,
                Ok(Some(BrainEvent::Update {
                    update: Update::Ready(Action::Inspect { .. }),
                    ..
                }))
            ));
        }
        server.await.unwrap();
    }
}

fn executed() -> ResultMsg {
    let now = Instant::now();
    ResultMsg::Executed {
        receipt: deskdive::desktop::Receipt {
            observation_id: 42,
            started_at: now,
            completed_at: now,
        },
        timings: deskdive::control::Timings {
            queued: Duration::ZERO,
            grounding: None,
            execution: Duration::ZERO,
        },
    }
}

fn feedback(id: &str, result: ResultMsg) -> BrainInput {
    BrainInput::ToolResult {
        command_id: id.into(),
        result,
    }
}

#[tokio::test]
async fn chat_finishes_one_executed_action_and_replays_the_real_result() {
    for adapter in ["openai-compat", "deepseek-chat", "ollama", "anthropic"] {
        let listener = bind().await;
        let mut p = profile(&listener, adapter);
        p.thinking = Some(adapter == "deepseek-chat");
        let model = brain::build(&p, None).unwrap();
        let server = tokio::spawn(async move {
            let first = Request::read(&listener).await;
            let body = first.json();
            for tool in body["tools"].as_array().unwrap() {
                let (name, schema) = if adapter == "anthropic" {
                    (&tool["name"], &tool["input_schema"])
                } else {
                    (&tool["function"]["name"], &tool["function"]["parameters"])
                };
                let eligible = matches!(
                    name.as_str().unwrap(),
                    "annotate"
                        | "circle"
                        | "box"
                        | "arrow"
                        | "label"
                        | "clear"
                        | "key"
                        | "text"
                        | "move"
                        | "click"
                        | "drag"
                        | "scroll"
                );
                assert_eq!(
                    schema["properties"]["finish_on_success"]["type"] == "boolean",
                    eligible,
                    "{name}"
                );
                assert!(
                    !schema["required"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|s| s == "finish_on_success")
                );
            }
            let args = json!({"finish_on_success":true});
            match adapter {
                "anthropic" => first.respond("text/event-stream",concat!(
                    "data: {\"type\":\"content_block_start\",\"content_block\":{\"type\":\"tool_use\",\"name\":\"clear\",\"id\":\"t\",\"input\":{\"finish_on_success\":true}}}\n\n",
                    "data: {\"type\":\"message_stop\"}\n\n"
                )).await,
                "ollama" => first.respond("application/json",&json!({"message":{"tool_calls":[{"id":"t","function":{"name":"clear","arguments":args}}]},"done":true}).to_string()).await,
                _ => {
                    let mut delta=chat_tool("t","clear",&args.to_string());
                    delta["content"]=json!("Clearing");
                    delta["reasoning_content"]=json!("original");
                    first.chat(&[delta],"tool_calls").await;
                }
            }
            if adapter == "anthropic" {
                let failed = Request::read(&listener).await;
                let messages = &failed.json()["messages"];
                assert_eq!(messages.as_array().unwrap().len(), 3);
                assert_eq!(messages[0]["content"].as_array().unwrap().len(), 1);
                let blocks = &messages[2]["content"];
                assert_eq!(blocks[0]["tool_use_id"], "t");
                assert_eq!(blocks[1]["text"], "discard");
                assert_eq!(blocks[2]["type"], "image");
                failed
                    .respond_with_status("500 Error", "application/json", "{}")
                    .await;
            }
            let next = Request::read(&listener).await;
            let messages = &next.json()["messages"];
            assert_eq!(messages[1]["role"], "assistant");
            let result = if adapter == "anthropic" {
                assert_eq!(messages.as_array().unwrap().len(), 3);
                assert_eq!(messages[0]["content"][1]["type"], "image");
                assert_eq!(messages[2]["role"], "user");
                let blocks = &messages[2]["content"];
                assert_eq!(blocks.as_array().unwrap().len(), 2);
                assert_eq!(blocks[0]["type"], "tool_result");
                assert_eq!(blocks[0]["tool_use_id"], "t");
                assert_eq!(blocks[1], json!({"type":"text","text":"again"}));
                &blocks[0]["content"]
            } else {
                assert_eq!(messages.as_array().unwrap().len(), 4);
                assert_eq!(messages[2]["role"], "tool");
                assert_eq!(messages[3]["content"], "again");
                if adapter == "ollama" {
                    assert_eq!(messages[2]["tool_name"], "clear");
                } else {
                    assert_eq!(messages[2]["tool_call_id"], "t");
                }
                if adapter == "deepseek-chat" {
                    assert_eq!(messages[1]["reasoning_content"], "original");
                }
                &messages[2]["content"]
            };
            let result: Value = serde_json::from_str(result.as_str().unwrap()).unwrap();
            assert_eq!(result["status"], "executed");
            assert_eq!(result["observation_id"], 42);
            match adapter {
                "anthropic" => {
                    next.respond("application/json", r#"{"type":"message_stop"}"#)
                        .await
                }
                "ollama" => {
                    next.respond(
                        "application/json",
                        r#"{"message":{"content":"ok"},"done":true}"#,
                    )
                    .await
                }
                _ => {
                    next.chat(
                        &[json!({"content":"ok","reasoning_content":"next"})],
                        "stop",
                    )
                    .await
                }
            }
        });
        let events = run(
            &*model,
            vec![
                frame(1, 8, 8),
                BrainInput::Text("clear".into()),
                frame(2, 0, 0),
                feedback("t", executed()),
            ],
        )
        .await;
        assert!(matches!(
            events.as_slice(),
            [.., BrainEvent::Update { .. }, BrainEvent::Finished]
        ));
        if matches!(adapter, "openai-compat" | "deepseek-chat") {
            assert_eq!(events[0], BrainEvent::TextDelta("Clearing".into()));
        }
        if adapter == "anthropic" {
            let input = stream::iter([frame(3, 12, 8), BrainInput::Text("discard".into())]).boxed();
            assert!(matches!(
                model.open(context(), input).try_next().await,
                Err(ModelError::Transport(_))
            ));
        }
        let events = run(&*model, vec![BrainInput::Text("again".into())]).await;
        assert_eq!(events.last(), Some(&BrainEvent::Finished));
        server.await.unwrap();
    }
}

#[tokio::test]
async fn only_the_requested_success_kind_can_finish_a_single_action() {
    use deskdive::{control::Evidence, models::Verdict};
    let verified = |verdict| {
        ResultMsg::Verified(Evidence {
            observation_id: 43,
            verdict,
            elapsed: Duration::ZERO,
        })
    };
    let click = json!({"target":"OK","finish_on_success":true});
    let hint = json!({"finish_on_success":true});
    for (name, args, result, finish) in [
        ("clear", json!({}), executed(), false),
        (
            "clear",
            json!({"finish_on_success":false}),
            executed(),
            false,
        ),
        (
            "clear",
            json!({"finish_on_success":null}),
            executed(),
            false,
        ),
        (
            "clear",
            hint.clone(),
            ResultMsg::Failed("failed".into()),
            false,
        ),
        (
            "clear",
            hint.clone(),
            ResultMsg::Nack {
                reason: "stale".into(),
                current_generation: 8,
                current_revision: 1,
            },
            false,
        ),
        ("inspect", hint, executed(), false),
        (
            "wait",
            json!({"ms":1,"finish_on_success":true}),
            executed(),
            false,
        ),
        (
            "semantic_action",
            json!({"intent":"focus_window","target":"Draft","expected_effect":"focused","finish_on_success":true}),
            executed(),
            false,
        ),
        ("click", click.clone(), executed(), false),
        (
            "click",
            click.clone(),
            verified(Verdict::Uncertain {
                reason: "unknown".into(),
            }),
            false,
        ),
        (
            "click",
            click.clone(),
            verified(Verdict::Contradicted {
                reason: "miss".into(),
            }),
            false,
        ),
        (
            "click",
            click,
            verified(Verdict::Confirmed {
                reason: "ok".into(),
            }),
            true,
        ),
    ] {
        let listener = bind().await;
        let model = brain::build(&profile(&listener, "openai-compat"), None).unwrap();
        let server = tokio::spawn(async move {
            Request::read(&listener)
                .await
                .chat(&[chat_tool("t", name, &args.to_string())], "tool_calls")
                .await;
            if !finish {
                let next = Request::read(&listener).await;
                assert_eq!(next.json()["messages"][2]["tool_call_id"], "t");
                next.chat(&[json!({"content":"checked"})], "stop").await;
            }
        });
        let events = run(
            &*model,
            vec![BrainInput::Text("go".into()), feedback("t", result)],
        )
        .await;
        assert_eq!(events.len(), if finish { 2 } else { 3 }, "{name}");
        assert_eq!(events.last(), Some(&BrainEvent::Finished));
        server.await.unwrap();
    }
}

#[tokio::test]
async fn compatible_effort_and_heartbeat_before_usage_and_null_delta_message() {
    for adapter in ["openai-compat", "cerebras"] {
        for effort in [Some("none"), Some(" low "), None, Some("  ")] {
            let listener = bind().await;
            let mut p = profile(&listener, adapter);
            p.reasoning_effort = effort.map(str::to_owned);
            p.thinking = Some(true);
            let model = brain::build(&p, None).unwrap();
            let server = tokio::spawn(async move {
                let req = Request::read(&listener).await;
                let body = req.json();
                assert_eq!(
                    body.get("reasoning_effort").cloned(),
                    effort
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(Value::from)
                );
                assert!(body.get("thinking").is_none() && body.get("extra_body").is_none());
                req.respond("text/event-stream",concat!(
                    "data:\n\ndata: {\"choices\":[],\"usage\":{}}\n\n",
                    "data: {\"choices\":[{\"delta\":null,\"message\":{\"content\":\"ok\"}}]}\n\n"
                )).await;
            });
            assert_eq!(
                run(&*model, vec![BrainInput::Text("hi".into())]).await,
                [BrainEvent::TextDelta("ok".into()), BrainEvent::Finished]
            );
            server.await.unwrap();
        }
    }
}

#[tokio::test]
async fn fragmented_calls_replay_only_their_own_signature_and_use_the_latest_batch_frame() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener, "openai-compat"), None).unwrap();
    let server = tokio::spawn(async move {
        let extra = json!({"google":{"thought_signature":"opaque"}});
        let deltas = [
            json!({"tool_calls":[{"index":4,"id":"a","extra_content":extra,"function":{"name":"clear","arguments":"{"}}]}),
            json!({"tool_calls":[{"index":null,"id":"a","function":{"name":"clear","arguments":"\"finish_on_success\":"}}]}),
            json!({"tool_calls":[{"extra_content":null,"function":{"arguments":"true}"}}]}),
            json!({"tool_calls":[{"index":5,"id":"b","function":{"name":"clear","arguments":{"finish_on_success":true}}}]}),
        ];
        Request::read(&listener)
            .await
            .chat(&deltas, "tool_calls")
            .await;
        let req = Request::read(&listener).await;
        let messages = &req.json()["messages"];
        let calls = &messages[1]["tool_calls"];
        assert_eq!(calls[0]["extra_content"], extra);
        assert!(calls[1].get("extra_content").is_none());
        assert_eq!(messages[2]["tool_call_id"], "a");
        assert_eq!(messages[3]["tool_call_id"], "b");
        let url = messages[4]["content"][0]["image_url"]["url"]
            .as_str()
            .unwrap();
        let jpeg = STANDARD.decode(url.split_once(',').unwrap().1).unwrap();
        assert_eq!(image::load_from_memory(&jpeg).unwrap().width(), 24);
        req.chat(&[chat_tool("c", "inspect", "{}")], "tool_calls")
            .await;
    });
    let events = run(
        &*model,
        vec![
            BrainInput::Text("go".into()),
            feedback("a", executed()),
            frame(2, 8, 8),
            feedback("b", executed()),
            frame(3, 16, 8),
            frame(4, 24, 8),
        ],
    )
    .await;
    assert_eq!(events.len(), 3);
    assert!(
        matches!(&events[2], BrainEvent::Update{envelope,..} if envelope.observation_id==Some(4) && envelope.seq==3)
    );
    server.await.unwrap();
}

#[tokio::test]
async fn incomplete_ambiguous_or_conflicting_chat_calls_fail_before_any_action() {
    let mut first = chat_tool("a", "clear", "{}");
    first["tool_calls"][0]["extra_content"] = json!({"google":{"thought_signature":"first"}});
    for deltas in [
        vec![],
        vec![chat_tool("a", "clear", r#"{"finish_on_success":"yes"}"#)],
        vec![
            first.clone(),
            json!({"tool_calls":[{"index":0,"extra_content":{"google":{"thought_signature":"other"}}}]}),
        ],
        vec![first.clone(), json!({"tool_calls":[{"index":0,"id":"b"}]})],
        vec![first.clone(), json!({"tool_calls":[{"index":"0"}]})],
        vec![
            first.clone(),
            json!({"tool_calls":[{"function":{"arguments":false}}]}),
        ],
        vec![
            json!({"tool_calls":[{"id":"a","function":{"name":"clear","arguments":{}}},{"id":"b","function":{"name":"clear","arguments":{}}}]}),
            json!({"tool_calls":[{"function":{"arguments":""}}]}),
        ],
    ] {
        let listener = bind().await;
        let model = brain::build(&profile(&listener, "openai-compat"), None).unwrap();
        let server = tokio::spawn(async move {
            Request::read(&listener)
                .await
                .chat(&deltas, "tool_calls")
                .await;
        });
        let input = stream::iter([BrainInput::Text("go".into())]).boxed();
        assert!(matches!(
            model.open(context(), input).try_next().await,
            Err(ModelError::Protocol(_))
        ));
        server.await.unwrap();
    }
}

#[tokio::test(start_paused = true)]
async fn live_sends_the_latest_waiting_frame_on_deadline_and_forgets_interrupted_frames() {
    use tokio::time::advance;
    // Inhibit auto-advance during loopback I/O, as in the 30 fps test.
    let (release, hold) = std::sync::mpsc::channel::<()>();
    let guard = tokio::task::spawn_blocking(move || hold.recv_timeout(Duration::from_secs(10)));
    let listener = bind().await;
    let live = brain::build(&live_profile(&listener), Some("live-test")).unwrap();
    let (tx, rx) = unbounded();
    let mut events = live.open(context(), rx.boxed());
    let (event_tx, mut event_rx) = unbounded();
    let client = tokio::spawn(async move {
        while let Some(event) = events.next().await {
            event_tx.unbounded_send(event.unwrap()).unwrap();
        }
    });
    let mut ws = live_server(&listener, true).await;
    let start = Instant::now();
    let video_width = |message: Value| {
        let data = message["realtimeInput"]["video"]["data"].as_str().unwrap();
        image::load_from_memory(&STANDARD.decode(data).unwrap())
            .unwrap()
            .width()
    };
    let audio = || tx.unbounded_send(BrainInput::Audio(vec![3, 4])).unwrap();
    tx.unbounded_send(frame(1, 8, 8)).unwrap();
    assert_eq!(video_width(receive(&mut ws).await), 8);
    advance(Duration::from_millis(200)).await;
    tx.unbounded_send(frame(2, 16, 8)).unwrap();
    advance(Duration::from_millis(44)).await;
    tx.unbounded_send(frame(3, 24, 8)).unwrap();
    audio();
    assert!(receive(&mut ws).await["realtimeInput"]["audio"].is_object());
    assert_eq!(start.elapsed(), Duration::from_millis(244));
    advance(Duration::from_millis(756)).await;
    assert_eq!(video_width(receive(&mut ws).await), 24);
    assert_eq!(start.elapsed(), Duration::from_secs(1));

    // A cancelled capture is invalid, even after the deadline. Encoding it would fail.
    tx.unbounded_send(frame(4, 0, 0)).unwrap();
    audio();
    assert!(receive(&mut ws).await["realtimeInput"]["audio"].is_object());
    send(&mut ws, json!({"serverContent":{"interrupted":true}})).await;
    assert_eq!(event_rx.next().await, Some(BrainEvent::Interrupted));
    advance(Duration::from_secs(1)).await;
    tx.unbounded_send(frame(5, 32, 8)).unwrap();
    assert_eq!(video_width(receive(&mut ws).await), 32);

    send(&mut ws, json!({"serverContent":{"interrupted":true}})).await;
    assert_eq!(event_rx.next().await, Some(BrainEvent::Interrupted));
    tx.unbounded_send(frame(6, 40, 8)).unwrap();
    advance(Duration::from_millis(500)).await;
    audio();
    assert!(receive(&mut ws).await["realtimeInput"]["audio"].is_object());
    advance(Duration::from_millis(500)).await;
    assert_eq!(video_width(receive(&mut ws).await), 40);
    assert_eq!(start.elapsed(), Duration::from_secs(3));
    tx.unbounded_send(frame(7, 0, 0)).unwrap();
    drop(tx);
    assert_eq!(
        receive(&mut ws).await["realtimeInput"]["audioStreamEnd"],
        true
    );
    send(&mut ws, json!({"serverContent":{"turnComplete":true}})).await;
    client.await.unwrap();
    drop(release);
    let _ = guard.await.unwrap();
}

#[tokio::test]
async fn anthropic_takeover_preserves_early_result_without_abandoned_merged_prompt() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener, "anthropic"), None).unwrap();
    let server = tokio::spawn(async move {
        for id in ["completed", "abandoned"] {
            let req = Request::read(&listener).await;
            let call = json!({"type":"content_block_start","content_block":{"type":"tool_use","id":id,"name":"clear","input":{"finish_on_success":true}}});
            let stop = json!({"type":"message_stop"});
            req.respond(
                "text/event-stream",
                &format!("data: {call}\n\ndata: {stop}\n\n"),
            )
            .await;
        }
        let req = Request::read(&listener).await;
        let messages = &req.json()["messages"];
        assert_eq!(messages.as_array().unwrap().len(), 3);
        let blocks = &messages[2]["content"];
        assert_eq!(blocks.as_array().unwrap().len(), 2);
        assert_eq!(blocks[0]["tool_use_id"], "completed");
        assert_eq!(blocks[1]["text"], "replacement");
        req.respond("application/json", r#"{"type":"message_stop"}"#)
            .await;
    });
    run(
        &*model,
        vec![
            BrainInput::Text("start".into()),
            feedback("completed", executed()),
            frame(2, 8, 8),
            BrainInput::Text("abandon".into()),
        ],
    )
    .await;
    let mut next = context();
    next.generation_id += 1;
    let input = stream::iter([BrainInput::Text("replacement".into())]).boxed();
    assert_eq!(
        model.open(next, input).try_next().await.unwrap(),
        Some(BrainEvent::Finished)
    );
    server.await.unwrap();
}

#[tokio::test]
async fn sparse_openai_call_cannot_be_preceded_by_an_unindexed_new_call() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener, "openai-compat"), None).unwrap();
    let server = tokio::spawn(async move {
        let deltas = [
            json!({"tool_calls":[{"index":4,"id":"a","function":{"name":"text","arguments":{"text":"hello"}}}]}),
            json!({"tool_calls":[{"id":"b","function":{"name":"key","arguments":{"chord":["Enter"]}}}]}),
        ];
        Request::read(&listener)
            .await
            .chat(&deltas, "tool_calls")
            .await;
    });
    let input = stream::iter([BrainInput::Text("go".into())]).boxed();
    let events = model.open(context(), input).collect::<Vec<_>>().await;
    assert!(matches!(events.as_slice(), [Err(ModelError::Protocol(_))]));
    server.await.unwrap();
}

#[tokio::test]
async fn anthropic_rejects_colliding_or_invalid_tool_indices_before_publishing() {
    for (first, second) in [
        (None, None),
        (Some(json!(0)), Some(json!(0))),
        (Some(json!(4)), None),
        (Some(json!("0")), Some(json!(1))),
    ] {
        let listener = bind().await;
        let model = brain::build(&profile(&listener, "anthropic"), Some("test")).unwrap();
        let server = tokio::spawn(async move {
            let mut data = String::new();
            for (id, index, input) in [
                ("a", first, json!({"finish_on_success":true})),
                ("b", second, json!({})),
            ] {
                let mut start = json!({"type":"content_block_start","content_block":{"type":"tool_use","id":id,"name":"clear","input":input}});
                let mut stop = json!({"type":"content_block_stop"});
                if let Some(index) = index {
                    start["index"] = index.clone();
                    stop["index"] = index;
                }
                data.push_str(&format!("data: {start}\n\ndata: {stop}\n\n"));
            }
            data.push_str("data: {\"type\":\"message_stop\"}\n\n");
            Request::read(&listener)
                .await
                .respond("text/event-stream", &data)
                .await;
        });
        let input = stream::iter([BrainInput::Text("go".into())]).boxed();
        let events = model.open(context(), input).collect::<Vec<_>>().await;
        assert!(matches!(events.as_slice(), [Err(ModelError::Protocol(_))]));
        server.await.unwrap();
    }
}

#[tokio::test]
async fn next_prompt_after_early_finish_uses_the_latest_available_observation() {
    for trailing in [true, false] {
        let listener = bind().await;
        let model = brain::build(&profile(&listener, "openai-compat"), None).unwrap();
        let server = tokio::spawn(async move {
            Request::read(&listener)
                .await
                .chat(
                    &[chat_tool("t", "clear", r#"{"finish_on_success":true}"#)],
                    "tool_calls",
                )
                .await;
            let next = Request::read(&listener).await;
            let body = next.json();
            let content = &body["messages"].as_array().unwrap().last().unwrap()["content"];
            assert_eq!(content[0]["text"], "next");
            let url = content[1]["image_url"]["url"].as_str().unwrap();
            let jpeg = STANDARD.decode(url.split_once(',').unwrap().1).unwrap();
            assert_eq!(
                image::load_from_memory(&jpeg).unwrap().width(),
                if trailing { 24 } else { 16 }
            );
            next.chat(&[chat_tool("u", "inspect", "{}")], "tool_calls")
                .await;
        });
        let mut inputs = vec![
            BrainInput::Text("clear".into()),
            frame(1, 8, 8),
            feedback("t", executed()),
            frame(2, 16, 8),
            BrainInput::Text("next".into()),
        ];
        if trailing {
            inputs.push(frame(3, 24, 8));
        }
        let events = run(&*model, inputs).await;
        assert!(
            matches!(&events[..], [BrainEvent::Update {envelope:first,..},BrainEvent::Finished,BrainEvent::Update{envelope:last,..}] if first.observation_id==Some(1) && last.observation_id==Some(if trailing {3} else {2}))
        );
        server.await.unwrap();
    }
}

#[tokio::test]
async fn continuous_observations_allow_a_prompt_and_cancellation() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener, "openai-compat"), None).unwrap();
    let server = tokio::spawn(async move {
        Request::read(&listener)
            .await
            .chat(&[chat_tool("t", "inspect", "{}")], "tool_calls")
            .await;
    });
    let mut id = 0;
    let observations = stream::repeat_with(move || {
        id += 1;
        assert!(id < 10000, "observation stream monopolized the executor");
        frame(id, 8, 8)
    });
    let ctx = context();
    let cancel = ctx.cancellation_token.clone();
    let input = stream::iter([BrainInput::Text("go".into())]).chain(observations);
    let mut events = model.open(ctx, input.boxed());
    assert!(
        matches!(events.try_next().await.unwrap(),Some(BrainEvent::Update{envelope,..}) if envelope.observation_id==Some(64))
    );
    tokio::spawn(async move {
        cancel.cancel();
    });
    assert!(matches!(
        events.try_next().await,
        Err(ModelError::Cancelled)
    ));
    server.await.unwrap();
}

// Drive the client only until the first video arrives. Leaving the output
// stream unpolled then lets the server and encoder become ready together.
async fn live_with_first_frame() -> (
    TestSocket,
    futures::channel::mpsc::UnboundedSender<BrainInput>,
    deskdive::models::Output<BrainEvent>,
) {
    let listener = bind().await;
    let live = brain::build(&live_profile(&listener), Some("live-test")).unwrap();
    let (tx, rx) = unbounded();
    let mut events = live.open(context(), rx.boxed());
    tx.unbounded_send(frame(11, 8, 8)).unwrap();
    let ws = tokio::select! {
        event = events.next() => panic!("unexpected event: {event:?}"),
        ws = async {
            let mut ws = live_server(&listener,true).await;
            assert!(receive(&mut ws).await["realtimeInput"]["video"].is_object());
            ws
        } => ws,
    };
    (ws, tx, events)
}

#[test]
fn ready_live_calls_use_the_sent_scene_and_interruptions_discard_completed_video() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .unwrap();
    runtime.block_on(async {
        for interrupted in [false,true] {
            let (mut ws,tx,mut events) = live_with_first_frame().await;
            ws.get_ref().set_nodelay(true).unwrap();
            tokio::time::pause();
            tokio::time::advance(Duration::from_secs(1)).await;
            tokio::time::resume();

            // Queue B's JPEG behind a gate on the only blocking worker.
            let (release,gate) = std::sync::mpsc::channel();
            let worker = tokio::task::spawn_blocking(move || gate.recv_timeout(Duration::from_secs(3)));
            tx.unbounded_send(frame(22,16,8)).unwrap();
            assert!(futures::poll!(events.next()).is_pending());
            let encoded = tokio::task::spawn_blocking(|| ());
            send(&mut ws,json!({"toolCall":{"functionCalls":[{"id":"a","name":"inspect","args":{}}]}})).await;
            if interrupted {
                send(&mut ws,json!({"serverContent":{"interrupted":true}})).await;
            }
            release.send(()).unwrap();
            worker.await.unwrap().unwrap();
            encoded.await.unwrap();
            tokio::time::sleep(Duration::from_millis(10)).await;

            assert!(matches!(events.try_next().await.unwrap(),Some(BrainEvent::Update{envelope,..}) if envelope.observation_id==Some(11)));
            if interrupted {
                assert_eq!(events.try_next().await.unwrap(),Some(BrainEvent::Interrupted));
            }
            tx.unbounded_send(BrainInput::Audio(vec![3])).unwrap();
            drop(tx);
            let client = tokio::spawn(async move { events.try_collect::<Vec<_>>().await.unwrap() });
            let mut videos = 0;
            loop {
                let message = receive(&mut ws).await;
                let input = &message["realtimeInput"];
                if input["video"].is_object() { videos += 1; }
                if input["audioStreamEnd"] == true { break; }
            }
            assert_eq!(videos,usize::from(!interrupted));
            send(&mut ws,json!({"serverContent":{"turnComplete":true}})).await;
            client.await.unwrap();
        }
    });
}

#[tokio::test]
async fn live_socket_flood_allows_audio_and_eof_before_the_backlog_drains() {
    let (mut ws, tx, mut events) = live_with_first_frame().await;
    for _ in 0..512 {
        ws.feed(Message::text(
            r#"{"serverContent":{"outputTranscription":{"text":"busy"}}}"#,
        ))
        .await
        .unwrap();
    }
    ws.flush().await.unwrap();
    tokio::time::sleep(Duration::from_millis(10)).await;
    tx.unbounded_send(BrainInput::Audio(vec![5])).unwrap();
    drop(tx);
    let mut seen = 0;
    tokio::select! {
        _ = async {
            while let Some(event) = events.try_next().await.unwrap() {
                assert!(matches!(event,BrainEvent::TextDelta(_)));
                seen += 1;
                assert!(seen < 256, "socket backlog starved local input");
                tokio::task::yield_now().await;
            }
        } => panic!("unexpected end"),
        _ = async {
            assert!(receive(&mut ws).await["realtimeInput"]["audio"].is_object());
            assert_eq!(receive(&mut ws).await["realtimeInput"]["audioStreamEnd"],true);
        } => {}
    }
}

#[tokio::test]
async fn live_discards_a_waiting_frame_when_eof_is_ready_at_the_cooldown_boundary() {
    let (mut ws, tx, mut events) = live_with_first_frame().await;
    tokio::time::pause();
    tx.unbounded_send(BrainInput::Audio(vec![3])).unwrap();
    tx.unbounded_send(frame(22, 0, 0)).unwrap();
    assert!(futures::poll!(events.next()).is_pending());
    tokio::time::advance(Duration::from_secs(1)).await;
    drop(tx);
    tokio::time::resume();
    let client = tokio::spawn(async move { events.try_collect::<Vec<_>>().await.unwrap() });
    assert!(receive(&mut ws).await["realtimeInput"]["audio"].is_object());
    assert_eq!(
        receive(&mut ws).await["realtimeInput"]["audioStreamEnd"],
        true
    );
    send(&mut ws, json!({"serverContent":{"turnComplete":true}})).await;
    assert_eq!(client.await.unwrap(), [BrainEvent::Finished]);
}

#[test]
fn live_scene_attribution_survives_deep_backlog_without_starving_input() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .unwrap();
    runtime.block_on(async {
        let (mut ws, tx, mut events) = live_with_first_frame().await;
        ws.get_ref().set_nodelay(true).unwrap();
        tokio::time::pause();
        tokio::time::advance(Duration::from_secs(1)).await;
        tokio::time::resume();

        // The single blocking worker runs the gate, JPEG B, then the marker.
        let (release, gate) = std::sync::mpsc::channel();
        let worker = tokio::task::spawn_blocking(move || gate.recv_timeout(Duration::from_secs(3)));
        tx.unbounded_send(frame(22, 16, 8)).unwrap();
        assert!(futures::poll!(events.next()).is_pending());
        let encoded = tokio::task::spawn_blocking(|| ());
        for _ in 0..512 {
            ws.feed(Message::text(
                r#"{"serverContent":{"outputTranscription":{"text":"busy"}}}"#,
            ))
            .await
            .unwrap();
        }
        send(
            &mut ws,
            json!({"toolCall":{"functionCalls":[{"id":"a","name":"inspect","args":{}}]}}),
        )
        .await;
        release.send(()).unwrap();
        worker.await.unwrap().unwrap();
        encoded.await.unwrap();
        tokio::time::sleep(Duration::from_millis(10)).await;

        // Queue audio after the drain starts. The client must send it even
        // while event delivery is backpressured and B is waiting to transmit.
        assert!(matches!(
            events.try_next().await.unwrap(),
            Some(BrainEvent::TextDelta(_))
        ));
        tx.unbounded_send(BrainInput::Audio(vec![5])).unwrap();
        drop(tx);
        for _ in 1..32 {
            assert!(matches!(
                events.try_next().await.unwrap(),
                Some(BrainEvent::TextDelta(_))
            ));
        }
        let audio = tokio::time::timeout(Duration::from_secs(1), receive(&mut ws))
            .await
            .unwrap();
        assert!(audio["realtimeInput"]["audio"].is_object());
        for _ in 32..512 {
            assert!(matches!(
                events.try_next().await.unwrap(),
                Some(BrainEvent::TextDelta(_))
            ));
        }
        assert!(matches!(events.try_next().await.unwrap(),
            Some(BrainEvent::Update { envelope, .. }) if envelope.observation_id == Some(11)));
        let client = tokio::spawn(events.try_collect::<Vec<_>>());
        assert!(receive(&mut ws).await["realtimeInput"]["video"].is_object());
        assert_eq!(
            receive(&mut ws).await["realtimeInput"]["audioStreamEnd"],
            true
        );
        send(&mut ws, json!({"serverContent":{"turnComplete":true}})).await;
        assert_eq!(client.await.unwrap().unwrap(), [BrainEvent::Finished]);
    });
}

#[tokio::test]
async fn openai_rejects_non_string_tool_call_id() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener, "openai-compat"), None).unwrap();
    let server = tokio::spawn(async move {
        let deltas = [
            json!({"tool_calls":[{"index":4,"id":"a","function":{"name":"text","arguments":""}}]}),
            json!({"tool_calls":[{"id":2,"function":{"name":"text","arguments":{"text":"B","finish_on_success":true}}}]}),
        ];
        Request::read(&listener)
            .await
            .chat(&deltas, "tool_calls")
            .await;
    });
    let input = stream::iter([BrainInput::Text("go".into())]).boxed();
    let events = model.open(context(), input).collect::<Vec<_>>().await;
    assert!(matches!(events.as_slice(), [Err(ModelError::Protocol(_))]));
    server.await.unwrap();
}

#[tokio::test]
async fn live_sends_immediately_eligible_screenshot_before_eof() {
    let listener = bind().await;
    let live = brain::build(&live_profile(&listener), Some("live-test")).unwrap();
    let server = tokio::spawn(async move {
        let mut ws = live_server(&listener, true).await;
        assert!(receive(&mut ws).await["realtimeInput"]["audio"].is_object());
        let video = receive(&mut ws).await;
        assert_eq!(video["realtimeInput"]["video"]["mimeType"], "image/jpeg");
        let data = video["realtimeInput"]["video"]["data"].as_str().unwrap();
        assert_eq!(
            image::load_from_memory(&STANDARD.decode(data).unwrap())
                .unwrap()
                .width(),
            16
        );
        assert_eq!(
            receive(&mut ws).await["realtimeInput"]["audioStreamEnd"],
            true
        );
        send(&mut ws, json!({"serverContent":{"turnComplete":true}})).await;
    });
    let events = run(&*live, vec![BrainInput::Audio(vec![55]), frame(11, 16, 8)]).await;
    assert_eq!(events, [BrainEvent::Finished]);
    server.await.unwrap();
}

#[tokio::test]
async fn live_coalesces_ready_newer_observation_at_cooldown_expiry() {
    let (mut ws, tx, mut events) = live_with_first_frame().await;
    tokio::time::pause();
    tx.unbounded_send(frame(22, 16, 8)).unwrap();
    assert!(futures::poll!(events.next()).is_pending());
    // Keep the client unpolled until the queued F3 and timer are both ready.
    tx.unbounded_send(frame(33, 24, 8)).unwrap();
    tokio::time::advance(Duration::from_secs(1)).await;
    tokio::time::resume();
    let client = tokio::spawn(events.try_collect::<Vec<_>>());
    let video = receive(&mut ws).await;
    let data = video["realtimeInput"]["video"]["data"].as_str().unwrap();
    assert_eq!(
        image::load_from_memory(&STANDARD.decode(data).unwrap())
            .unwrap()
            .width(),
        24
    );
    drop(tx);
    send(&mut ws, json!({"serverContent":{"turnComplete":true}})).await;
    assert_eq!(client.await.unwrap().unwrap(), [BrainEvent::Finished]);
}

#[tokio::test]
async fn live_admits_post_deadline_screenshot_before_eof_even_after_cached_frame() {
    let (mut ws, tx, mut events) = live_with_first_frame().await;
    tokio::time::pause();
    tx.unbounded_send(BrainInput::Audio(vec![1])).unwrap();
    tx.unbounded_send(frame(22, 16, 8)).unwrap();
    assert!(futures::poll!(events.next()).is_pending());
    tokio::time::advance(Duration::from_secs(1)).await;
    // Resume the client with the timer, fresh capture and EOF all ready.
    tx.unbounded_send(frame(33, 24, 8)).unwrap();
    drop(tx);
    tokio::time::resume();
    let client = tokio::spawn(events.try_collect::<Vec<_>>());
    assert!(receive(&mut ws).await["realtimeInput"]["audio"].is_object());
    let video = receive(&mut ws).await;
    let data = video["realtimeInput"]["video"]["data"]
        .as_str()
        .expect("expected fresh video before audioStreamEnd");
    assert_eq!(
        image::load_from_memory(&STANDARD.decode(data).unwrap())
            .unwrap()
            .width(),
        24
    );
    assert_eq!(
        receive(&mut ws).await["realtimeInput"]["audioStreamEnd"],
        true
    );
    send(&mut ws, json!({"serverContent":{"turnComplete":true}})).await;
    assert_eq!(client.await.unwrap().unwrap(), [BrainEvent::Finished]);
}

#[tokio::test]
async fn live_cooldown_drain_reaches_latest_observation_across_interleaved_audio_and_tokio_mpsc() {
    let listener = bind().await;
    let live = brain::build(&live_profile(&listener), Some("live-test")).unwrap();
    let (tx, mut rx) = tokio::sync::mpsc::channel(16);
    let input = stream::poll_fn(move |cx| rx.poll_recv(cx)).boxed();
    let mut events = live.open(context(), input);
    tx.send(frame(11, 8, 8)).await.unwrap();
    let mut ws = tokio::select! {
        event = events.next() => panic!("unexpected event: {event:?}"),
        ws = async {
            let mut ws = live_server(&listener, true).await;
            assert!(receive(&mut ws).await["realtimeInput"]["video"].is_object());
            ws
        } => ws,
    };
    tokio::time::pause();
    tx.send(frame(22, 16, 8)).await.unwrap();
    assert!(futures::poll!(events.next()).is_pending());
    assert_eq!(tx.capacity(), 16);
    for sample in [1, 2] {
        tx.send(BrainInput::Audio(vec![sample])).await.unwrap();
    }
    tx.send(frame(33, 24, 8)).await.unwrap();
    tokio::time::advance(Duration::from_secs(1)).await;
    tokio::time::resume();
    let client = tokio::spawn(events.try_collect::<Vec<_>>());
    for sample in [1_i16, 2] {
        let audio = receive(&mut ws).await;
        assert_eq!(
            audio["realtimeInput"]["audio"]["data"],
            STANDARD.encode(sample.to_le_bytes())
        );
    }
    let video = receive(&mut ws).await;
    let data = video["realtimeInput"]["video"]["data"].as_str().unwrap();
    assert_eq!(
        image::load_from_memory(&STANDARD.decode(data).unwrap())
            .unwrap()
            .width(),
        24
    );
    drop(tx);
    assert_eq!(
        receive(&mut ws).await["realtimeInput"]["audioStreamEnd"],
        true
    );
    send(&mut ws, json!({"serverContent":{"turnComplete":true}})).await;
    assert_eq!(client.await.unwrap().unwrap(), [BrainEvent::Finished]);
}

#[tokio::test]
async fn live_cooldown_expiry_drains_cached_and_fresh_observations_before_eof() {
    let (mut ws, tx, mut events) = live_with_first_frame().await;
    tokio::time::pause();
    tx.unbounded_send(BrainInput::Audio(vec![1])).unwrap();
    tx.unbounded_send(frame(22, 16, 8)).unwrap();
    assert!(futures::poll!(events.next()).is_pending());

    // Resume with both the timer and F3 ready, followed by fresh F4 and EOF.
    tx.unbounded_send(frame(33, 24, 8)).unwrap();
    tokio::time::advance(Duration::from_secs(1)).await;
    tx.unbounded_send(frame(44, 32, 8)).unwrap();
    drop(tx);
    tokio::time::resume();

    let client = tokio::spawn(events.try_collect::<Vec<_>>());
    assert!(receive(&mut ws).await["realtimeInput"]["audio"].is_object());
    let video = receive(&mut ws).await;
    let data = video["realtimeInput"]["video"]["data"].as_str().unwrap();
    assert_eq!(
        image::load_from_memory(&STANDARD.decode(data).unwrap())
            .unwrap()
            .width(),
        32
    );
    assert_eq!(
        receive(&mut ws).await["realtimeInput"]["audioStreamEnd"],
        true
    );
    send(&mut ws, json!({"serverContent":{"turnComplete":true}})).await;
    assert_eq!(client.await.unwrap().unwrap(), [BrainEvent::Finished]);
}

#[tokio::test]
async fn chat_tools_distinguish_stop_from_completion_and_normalize_string_query_prefix() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener, "openai-compat"), None).unwrap();
    let server = tokio::spawn(async move {
        let req = Request::read(&listener).await;
        let tools = req.json()["tools"].as_array().unwrap().clone();
        let stop_desc = tools
            .iter()
            .find(|t| t["function"]["name"] == "stop")
            .unwrap()["function"]["description"]
            .as_str()
            .unwrap()
            .to_owned();
        let click_desc = tools
            .iter()
            .find(|t| t["function"]["name"] == "click")
            .unwrap()["function"]["description"]
            .as_str()
            .unwrap()
            .to_owned();
        assert!(stop_desc.contains("Never call stop to complete"));
        assert!(click_desc.contains("uncertain"));
        req.chat(
            &[
                json!({"tool_calls":[{"index":0,"id":"q1","type":"function","function":{"name":"click","arguments":r#"{"target":"query: Issues tab"}"#}}]}),
                json!({"tool_calls":[{"index":1,"id":"q2","type":"function","function":{"name":"click","arguments":r#"{"target":"Query:  RUN "}"#}}]}),
                json!({"tool_calls":[{"index":2,"id":"q3","type":"function","function":{"name":"click","arguments":r#"{"target":"query:"}"#}}]}),
            ],
            "tool_calls",
        )
        .await;
    });
    let events = run(&*model, vec![BrainInput::Text("Issues".into())]).await;
    assert_eq!(events.len(), 3);
    assert!(matches!(
        &events[0],
        BrainEvent::Update {
            update: deskdive::control::Update::Ready(deskdive::control::Action::Click {
                target: deskdive::models::Target::Query(q),
                ..
            }),
            ..
        } if q == "Issues tab"
    ));
    assert!(matches!(
        &events[1],
        BrainEvent::Update {
            update: deskdive::control::Update::Ready(deskdive::control::Action::Click {
                target: deskdive::models::Target::Query(q),
                ..
            }),
            ..
        } if q == "RUN"
    ));
    assert!(matches!(
        &events[2],
        BrainEvent::Update {
            update: deskdive::control::Update::Ready(deskdive::control::Action::Click {
                target: deskdive::models::Target::Query(q),
                ..
            }),
            ..
        } if q == "query:"
    ));
    server.await.unwrap();
}

#[tokio::test]
async fn openai_unindexed_continuation_matches_known_call_id_across_multiple_calls() {
    let listener = bind().await;
    let model = brain::build(&profile(&listener, "openai-compat"), None).unwrap();
    let server = tokio::spawn(async move {
        let deltas = [
            json!({"tool_calls":[
                {"index":0,"id":"c1","function":{"name":"text","arguments":"{\"text\":"}},
                {"index":1,"id":"c2","function":{"name":"key","arguments":"{\"chord\":[\"Enter\"]}"}}
            ]}),
            json!({"tool_calls":[{"id":"c1","function":{"arguments":"\"hi\"}"}}]}),
        ];
        Request::read(&listener)
            .await
            .chat(&deltas, "tool_calls")
            .await;
    });
    let events = run(&*model, vec![BrainInput::Text("go".into())]).await;
    assert_eq!(events.len(), 2);
    assert!(matches!(
        &events[0],
        BrainEvent::Update {
            update: deskdive::control::Update::Ready(deskdive::control::Action::Text(s)),
            ..
        } if s == "hi"
    ));
    assert!(matches!(
        &events[1],
        BrainEvent::Update {
            update: deskdive::control::Update::Ready(deskdive::control::Action::Key { chord }),
            ..
        } if chord == &["Enter"]
    ));
    server.await.unwrap();
}

#[tokio::test]
async fn live_cooldown_drain_handles_over_64_audio_packets_before_fresh_frame_and_eof() {
    let (mut ws, tx, mut events) = live_with_first_frame().await;
    tokio::time::pause();
    tx.unbounded_send(frame(22, 16, 8)).unwrap();
    assert!(futures::poll!(events.next()).is_pending());
    tokio::time::advance(Duration::from_secs(1)).await;
    for i in 0_i16..66 {
        tx.unbounded_send(BrainInput::Audio(vec![i])).unwrap();
    }
    tx.unbounded_send(frame(33, 24, 8)).unwrap();
    drop(tx);
    tokio::time::resume();

    let client = tokio::spawn(events.try_collect::<Vec<_>>());
    for _ in 0..66 {
        assert!(receive(&mut ws).await["realtimeInput"]["audio"].is_object());
    }
    let video = receive(&mut ws).await;
    let data = video["realtimeInput"]["video"]["data"].as_str().unwrap();
    assert_eq!(
        image::load_from_memory(&STANDARD.decode(data).unwrap())
            .unwrap()
            .width(),
        24
    );
    assert_eq!(
        receive(&mut ws).await["realtimeInput"]["audioStreamEnd"],
        true
    );
    send(&mut ws, json!({"serverContent":{"turnComplete":true}})).await;
    assert_eq!(client.await.unwrap().unwrap(), [BrainEvent::Finished]);
}

#[test]
fn live_defers_tool_result_until_cancellation_behind_transcription_is_processed() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .unwrap();
    runtime.block_on(async {
        let (mut ws, tx, mut events) = live_with_first_frame().await;
        ws.get_ref().set_nodelay(true).unwrap();
        send(
            &mut ws,
            json!({"toolCall":{"functionCalls":[{"id":"job","name":"clear","args":{}}]}}),
        )
        .await;
        let Some(Ok(BrainEvent::Update { envelope, .. })) = events.next().await else {
            panic!("expected tool update");
        };
        assert_eq!(envelope.command_id, "job");

        tokio::time::pause();
        tokio::time::advance(Duration::from_secs(1)).await;
        tokio::time::resume();

        let (release, gate) = std::sync::mpsc::channel();
        let worker = tokio::task::spawn_blocking(move || gate.recv_timeout(Duration::from_secs(3)));
        tx.unbounded_send(frame(22, 16, 8)).unwrap();
        assert!(futures::poll!(events.next()).is_pending());
        let encoded = tokio::task::spawn_blocking(|| ());

        send(
            &mut ws,
            json!({"serverContent":{"inputTranscription":{"text":"wait"}}}),
        )
        .await;
        send(&mut ws, json!({"toolCallCancellation":{"ids":["job"]}})).await;
        tx.unbounded_send(tool_result("job")).unwrap();
        release.send(()).unwrap();
        worker.await.unwrap().unwrap();
        encoded.await.unwrap();
        tokio::time::sleep(Duration::from_millis(10)).await;
        drop(tx);

        let client = tokio::spawn(events.try_collect::<Vec<_>>());
        send(&mut ws, json!({"serverContent":{"turnComplete":true}})).await;
        let out = client.await.unwrap().unwrap();
        assert!(
            out.iter().any(|e| matches!(
                e,
                BrainEvent::Update {
                    envelope,
                    update: deskdive::control::Update::Cancelled(_),
                } if envelope.command_id == "job"
            )),
            "expected Cancelled update, got {out:?}"
        );
        assert!(matches!(
            ws.next().await,
            None | Some(Ok(tokio_tungstenite::tungstenite::Message::Close(_)))
        ));
    });
}

/// The owner queues a typed command before its screenshot. Gemini gets the
/// screenshot and text atomically in one `clientContent` turn (avoiding the
/// server race between `realtimeInput.video` and `realtimeInput.text`), a turn
/// ending on an unanswered tool call stays open until the response turn
/// completes, and a post-action screenshot rides inside `toolResponse.parts`.
#[tokio::test]
async fn gemini_live_sends_typed_text_after_its_screenshot_and_waits_for_tool_turns() {
    let listener = bind().await;
    let live = brain::build(&live_profile(&listener), Some("live-test")).unwrap();
    let (tx, rx) = unbounded();
    tx.unbounded_send(BrainInput::Text("go".into())).unwrap();
    tx.unbounded_send(frame(11, 8, 8)).unwrap();
    let mut events = live.open(context(), rx.boxed());
    let mut ws = tokio::select! {
        event = events.next() => panic!("unexpected event: {event:?}"),
        ws = async {
            let mut ws = live_server(&listener, true).await;
            let turn = receive(&mut ws).await;
            assert_eq!(turn["clientContent"]["turnComplete"], true);
            let parts = turn["clientContent"]["turns"][0]["parts"].as_array().unwrap();
            assert_eq!(parts[0]["inlineData"]["mimeType"], "image/jpeg");
            assert_eq!(parts[1]["text"], "go");
            ws
        } => ws,
    };
    send(
        &mut ws,
        json!({"toolCall":{"functionCalls":[{"id":"a","name":"inspect","args":{}}]}}),
    )
    .await;
    send(&mut ws, json!({"serverContent":{"turnComplete":true}})).await;
    assert!(matches!(
        events.try_next().await.unwrap(),
        Some(BrainEvent::Update { envelope, .. }) if envelope.command_id == "a"
    ));
    assert!(
        tokio::time::timeout(Duration::from_millis(200), events.next())
            .await
            .is_err(),
        "a turn waiting on a tool response must not finish"
    );
    tx.unbounded_send(tool_result("a")).unwrap();
    tx.unbounded_send(frame(12, 8, 8)).unwrap();
    let client = tokio::spawn(async move {
        let mut seen = Vec::new();
        while let Some(event) = events.try_next().await.unwrap() {
            let done = event == BrainEvent::Finished;
            seen.push(event);
            if done {
                break;
            }
        }
        seen
    });
    let reply = receive(&mut ws).await;
    let response = &reply["toolResponse"]["functionResponses"][0];
    assert_eq!(response["id"], "a");
    assert_eq!(response["parts"][0]["inlineData"]["mimeType"], "image/jpeg");
    send(&mut ws, json!({"serverContent":{"turnComplete":true}})).await;
    assert_eq!(client.await.unwrap(), [BrainEvent::Finished]);
    drop(tx);
}

#[tokio::test]
async fn gemini_live_sends_text_immediately_when_no_screenshot_is_pending() {
    let listener = bind().await;
    let live = brain::build(&live_profile(&listener), Some("live-test")).unwrap();
    let (tx, rx) = unbounded();
    tx.unbounded_send(BrainInput::Text("ready".into())).unwrap();
    // Keep `tx` open, matching an interactive headless or text-only session.
    let mut events = live.open(context(), rx.boxed());
    let mut ws = tokio::select! {
        event = events.next() => panic!("unexpected event: {event:?}"),
        ws = async {
            let mut ws = live_server(&listener, true).await;
            let message = tokio::time::timeout(Duration::from_millis(150), receive(&mut ws))
                .await
                .expect("text must not wait 400ms when no screenshot is queued");
            assert_eq!(message["realtimeInput"]["text"], "ready");
            ws
        } => ws,
    };
    send(&mut ws, json!({"serverContent":{"turnComplete":true}})).await;
    assert_eq!(events.try_next().await.unwrap(), Some(BrainEvent::Finished));
    drop(tx);
}

#[tokio::test]
async fn gemini_live_reuses_warm_socket_across_turns_and_resumes_after_go_away() {
    let listener = bind().await;
    let live = brain::build(&live_profile(&listener), Some("live-test")).unwrap();

    // Turn 1: open with live channel, finish cleanly, then drop stream to park socket.
    let (tx1, rx1) = unbounded();
    tx1.unbounded_send(BrainInput::Text("first".into()))
        .unwrap();
    let mut events1 = live.open(context(), rx1.boxed());
    let mut ws1 = tokio::select! {
        event = events1.next() => panic!("unexpected event: {event:?}"),
        ws = async {
            let mut ws = accept_hdr_async(
                accept_live_connection(&listener).await,
                |_req: &WsRequest, res: WsResponse| Ok(res),
            )
            .await
            .unwrap();
            let setup = receive(&mut ws).await;
            let setup = &setup["setup"];
            assert!(setup["systemInstruction"]["parts"][0]["text"].is_string());
            let vad = &setup["realtimeInputConfig"]["automaticActivityDetection"];
            assert_eq!(vad["startOfSpeechSensitivity"], "START_SENSITIVITY_HIGH");
            assert_eq!(vad["endOfSpeechSensitivity"], "END_SENSITIVITY_HIGH");
            assert_eq!(vad["prefixPaddingMs"], 20);
            assert_eq!(vad["silenceDurationMs"], 400);
            assert!(setup["contextWindowCompression"]["slidingWindow"].is_object());
            assert!(setup["sessionResumption"].is_object());
            let decls = setup["tools"][0]["functionDeclarations"]
                .as_array()
                .unwrap();
            assert!(decls.iter().all(|d| d["behavior"] == "NON_BLOCKING"));
            send(&mut ws, json!({"setupComplete":{}})).await;
            assert_eq!(receive(&mut ws).await["realtimeInput"]["text"], "first");
            ws
        } => ws,
    };
    send(
        &mut ws1,
        json!({"sessionResumptionUpdate":{"newHandle":"resume-tok-1","resumable":true}}),
    )
    .await;
    send(&mut ws1, json!({"serverContent":{"turnComplete":true}})).await;
    assert_eq!(
        events1.try_next().await.unwrap(),
        Some(BrainEvent::Finished)
    );
    // Dropping the stream while input stays open parks the healthy socket.
    drop(events1);
    drop(tx1);

    // Turn 2: reuses the exact same WebSocket with no second connection.
    let (tx2, rx2) = unbounded();
    tx2.unbounded_send(BrainInput::Text("second".into()))
        .unwrap();
    let mut events2 = live.open(context(), rx2.boxed());
    let server_turn2 = async {
        assert_eq!(receive(&mut ws1).await["realtimeInput"]["text"], "second");
        send(&mut ws1, json!({"goAway":{"timeLeft":"5s"}})).await;
        send(&mut ws1, json!({"serverContent":{"turnComplete":true}})).await;
    };
    let (ev2, ()) = tokio::join!(events2.try_next(), server_turn2);
    assert_eq!(ev2.unwrap(), Some(BrainEvent::Finished));
    assert_no_live_connection(&listener).await;
    drop(events2);
    drop(tx2);

    // Turn 3: after goAway, reconnects with the saved sessionResumption handle.
    let (tx3, rx3) = unbounded();
    tx3.unbounded_send(BrainInput::Text("third".into()))
        .unwrap();
    let mut events3 = live.open(context(), rx3.boxed());
    let mut ws2 = tokio::select! {
        event = events3.next() => panic!("unexpected event: {event:?}"),
        ws = async {
            let mut ws = accept_hdr_async(
                accept_live_connection(&listener).await,
                |_req: &WsRequest, res: WsResponse| Ok(res),
            )
            .await
            .unwrap();
            let setup = receive(&mut ws).await;
            assert_eq!(setup["setup"]["sessionResumption"]["handle"], "resume-tok-1");
            send(&mut ws, json!({"setupComplete":{}})).await;
            assert_eq!(receive(&mut ws).await["realtimeInput"]["text"], "third");
            ws
        } => ws,
    };
    send(&mut ws2, json!({"serverContent":{"turnComplete":true}})).await;
    assert_eq!(
        events3.try_next().await.unwrap(),
        Some(BrainEvent::Finished)
    );
    drop(events3);
    drop(tx3);
    live.close_idle(&context().session_id);
}

#[tokio::test]
async fn gemini_live_background_thinking_sets_non_blocking_tools_and_waits_for_idle() {
    let listener = bind().await;
    let mut profile = live_profile(&listener);
    profile.reasoning_effort = Some("low".into());
    let live = brain::build(&profile, Some("live-test")).unwrap();
    let (tx, rx) = unbounded();
    tx.unbounded_send(BrainInput::Text("plan".into())).unwrap();
    let mut events = live.open(context(), rx.boxed());
    let mut ws = tokio::select! {
        event = events.next() => panic!("unexpected event: {event:?}"),
        ws = async {
            let mut ws = accept_hdr_async(
                accept_live_connection(&listener).await,
                |_req: &WsRequest, res: WsResponse| Ok(res),
            )
            .await
            .unwrap();
            let setup = receive(&mut ws).await;
            assert_eq!(
                setup["setup"]["generationConfig"]["thinkingConfig"]["thinkingLevel"],
                "LOW"
            );
            let decls = setup["setup"]["tools"][0]["functionDeclarations"]
                .as_array()
                .unwrap();
            assert!(decls.iter().all(|d| d["behavior"] == "NON_BLOCKING"));
            send(&mut ws, json!({"setupComplete":{}})).await;
            assert_eq!(receive(&mut ws).await["realtimeInput"]["text"], "plan");
            ws
        } => ws,
    };
    // turnComplete with IN_PROGRESS must NOT finish the turn.
    send(
        &mut ws,
        json!({"serverContent":{"turnComplete":true,"interactionStatus":"IN_PROGRESS"}}),
    )
    .await;
    assert!(
        tokio::time::timeout(Duration::from_millis(100), events.next())
            .await
            .is_err(),
        "IN_PROGRESS must not emit Finished"
    );
    send(
        &mut ws,
        json!({"serverContent":{"interactionStatus":"IDLE"}}),
    )
    .await;
    assert_eq!(events.try_next().await.unwrap(), Some(BrainEvent::Finished));
    drop(tx);
}

#[tokio::test]
async fn gemini_live_warm_pre_connects_before_first_turn_and_close_idle_clears_it() {
    let listener = bind().await;
    let live = brain::build(&live_profile(&listener), Some("live-test")).unwrap();
    let session_id = context().session_id;
    live.warm(&session_id);
    let mut ws = live_server(&listener, true).await;
    // Now open turn 1 — it must reuse the pre-warmed socket with no second accept.
    let (tx, rx) = unbounded();
    tx.unbounded_send(BrainInput::Text("hi".into())).unwrap();
    let mut events = live.open(context(), rx.boxed());
    let server = async {
        assert_eq!(receive(&mut ws).await["realtimeInput"]["text"], "hi");
        send(&mut ws, json!({"serverContent":{"turnComplete":true}})).await;
    };
    let (ev, ()) = tokio::join!(events.try_next(), server);
    assert_eq!(ev.unwrap(), Some(BrainEvent::Finished));
    assert_no_live_connection(&listener).await;
    drop(events);
    drop(tx);
    live.close_idle(&session_id);
}

#[tokio::test]
async fn gemini_live_configures_voice_and_schedules_minimal_mode_tool_responses() {
    let listener = bind().await;
    let mut profile = live_profile(&listener);
    profile.voice = Some("Puck".into());
    let live = brain::build(&profile, Some("live-test")).unwrap();
    let (tx, rx) = unbounded();
    tx.unbounded_send(BrainInput::Text("go".into())).unwrap();
    let mut events = live.open(context(), rx.boxed());
    let mut ws = tokio::select! {
        event = events.next() => panic!("unexpected event: {event:?}"),
        ws = async {
            let mut ws = accept_hdr_async(
                accept_live_connection(&listener).await,
                |_req: &WsRequest, res: WsResponse| Ok(res),
            )
            .await
            .unwrap();
            let setup = receive(&mut ws).await;
            assert_eq!(
                setup["setup"]["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]
                    ["voiceName"],
                "Puck"
            );
            send(&mut ws, json!({"setupComplete":{}})).await;
            assert_eq!(receive(&mut ws).await["realtimeInput"]["text"], "go");
            ws
        } => ws,
    };
    send(
        &mut ws,
        json!({"toolCall":{"functionCalls":[
            {"id":"a","name":"wait","args":{"ms":1}},
            {"id":"b","name":"inspect","args":{}}
        ]}}),
    )
    .await;
    assert!(events.try_next().await.unwrap().is_some());
    assert!(events.try_next().await.unwrap().is_some());
    tx.unbounded_send(tool_result("a")).unwrap();
    tx.unbounded_send(tool_result("b")).unwrap();
    let reply = tokio::select! {
        event = events.next() => panic!("unexpected event before toolResponse: {event:?}"),
        reply = receive(&mut ws) => reply,
    };
    let responses = reply["toolResponse"]["functionResponses"]
        .as_array()
        .unwrap();
    assert_eq!(responses.len(), 2);
    assert_eq!(responses[0]["scheduling"], "SILENT");
    assert_eq!(responses[1]["scheduling"], "WHEN_IDLE");
    // Simulate a fast tool response racing the calling turn's closing pair.
    send(
        &mut ws,
        json!({"serverContent":{"generationComplete":true}}),
    )
    .await;
    send(&mut ws, json!({"serverContent":{"turnComplete":true}})).await;
    send(
        &mut ws,
        json!({"serverContent":{"outputTranscription":{"text":"Done."}}}),
    )
    .await;
    send(
        &mut ws,
        json!({"serverContent":{"generationComplete":true}}),
    )
    .await;
    send(&mut ws, json!({"serverContent":{"turnComplete":true}})).await;
    assert_eq!(
        events.try_next().await.unwrap(),
        Some(BrainEvent::TextDelta("Done.".into()))
    );
    assert_eq!(events.try_next().await.unwrap(), Some(BrainEvent::Finished));
    drop(events);
    drop(tx);
    live.close_idle(&context().session_id);
}
