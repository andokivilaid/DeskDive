use std::{sync::Arc, time::Duration};

use deskdive::{
    desktop::{Observation, Rect},
    models::{Ctx, ProfileConfig},
};
use image::{Rgba, RgbaImage};
use serde_json::Value;
use tokio::time::Instant;
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::{TcpListener, TcpStream},
    task::JoinHandle,
};
use tokio_util::sync::CancellationToken;

pub fn ctx() -> Ctx {
    Ctx {
        session_id: "lane-d".into(),
        generation_id: 3,
        deadline: Instant::now() + Duration::from_secs(5),
        cancellation_token: CancellationToken::new(),
    }
}

pub fn profile(adapter: &str, endpoint: Option<String>) -> ProfileConfig {
    ProfileConfig {
        adapter: adapter.into(),
        endpoint,
        model: None,
        api_key_env: None,
        thinking: None,
        reasoning_effort: None,
        voice: None,
    }
}

pub fn observation(id: u64) -> Observation {
    Observation {
        observation_id: id,
        captured_at: Instant::now(),
        bounds: Rect {
            x: -200,
            y: 50,
            width: 201,
            height: 101,
        },
        frame: Arc::new(RgbaImage::from_pixel(101, 51, Rgba([32, 64, 96, 255]))),
        active_window: None,
        pointer: None,
        monitors: vec![],
    }
}

pub struct Request {
    pub headers: String,
    pub body: Value,
}

pub async fn request(socket: &mut TcpStream) -> Request {
    let mut socket = BufReader::new(socket);
    let mut headers = String::new();
    while !headers.ends_with("\r\n\r\n") {
        assert_ne!(socket.read_line(&mut headers).await.unwrap(), 0);
    }
    let length = headers
        .lines()
        .find_map(|line| {
            let (key, value) = line.split_once(':')?;
            key.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse().unwrap())
        })
        .unwrap();
    let mut body = vec![0; length];
    socket.read_exact(&mut body).await.unwrap();
    Request {
        headers,
        body: serde_json::from_slice(&body).unwrap(),
    }
}

pub async fn http(responses: Vec<Value>) -> (String, JoinHandle<Vec<Request>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let mut requests = Vec::new();
        for response in responses {
            let (mut socket, _) = listener.accept().await.unwrap();
            requests.push(request(&mut socket).await);
            let body = response.to_string();
            let reply = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(reply.as_bytes()).await.unwrap();
        }
        requests
    });
    (url, server)
}

pub mod ws {
    use super::*;
    use futures::{SinkExt, StreamExt};
    use serde::Deserialize;
    use serde_json::json;
    use tokio::time::timeout;
    use tokio_tungstenite::{WebSocketStream, accept_async, tungstenite::Message};

    pub type Socket = WebSocketStream<TcpStream>;

    #[derive(Deserialize)]
    pub struct Packet {
        #[serde(default, with = "serde_bytes")]
        pub frame: Vec<u8>,
        #[serde(flatten)]
        pub fields: Value,
    }

    pub async fn listener() -> (TcpListener, String) {
        let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("ws://{}/ws", tcp.local_addr().unwrap());
        (tcp, url)
    }

    pub async fn receive(socket: &mut Socket, kind: &str) -> Packet {
        let data = timeout(Duration::from_secs(3), socket.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let Message::Binary(data) = data else {
            panic!("expected binary {kind}, got {data:?}")
        };
        let packet: Packet = rmp_serde::from_slice(&data).unwrap();
        assert_eq!(packet.fields["type"], kind);
        packet
    }

    pub async fn send(socket: &mut Socket, packet: Value) {
        let data = rmp_serde::to_vec_named(&packet).unwrap();
        socket.send(Message::Binary(data.into())).await.unwrap();
    }

    pub async fn connect(tcp: TcpListener) -> Socket {
        let (socket, _) = tcp.accept().await.unwrap();
        let mut socket = accept_async(socket).await.unwrap();
        let config = receive(&mut socket, "config").await.fields;
        assert_eq!(config["protocol_version"], 106);
        assert_eq!(config["platform"], std::env::consts::OS);
        assert!(config["features"].is_array());
        assert!(config["package_version"].is_string());
        socket
    }

    pub async fn view(socket: &mut Socket) -> Value {
        send(socket, json!({
            "type":"server_config", "protocol_version":106, "control_hz":30,
            "model":"dexter-1-0.8b", "allowed_features":[],
            "image_schedule":{"request_stride":4, "images_per_request":1, "image_stride":1, "image_on_every_capture":true},
            "combine":{"name":"play_steps", "numbers":{}},
            "play":{"button_threshold":0.5, "scroll_threshold":0.5, "scroll_gain":1., "cursor_deadzone":0.}
        })).await;
        let view = receive(socket, "view").await.fields;
        assert_eq!(view["wanted"]["w"], 101);
        assert_eq!(view["wanted"]["h"], 51);
        view["wanted"].clone()
    }

    pub async fn begin(tcp: TcpListener) -> (Socket, Value) {
        let mut socket = connect(tcp).await;
        let wanted = view(&mut socket).await;
        send(&mut socket, json!({"type":"view_set", "capture":wanted})).await;
        let warmup = receive(&mut socket, "warmup").await;
        assert!(warmup.frame.starts_with(&[255, 216]));
        assert_eq!(
            image::load_from_memory(&warmup.frame)
                .unwrap()
                .into_rgb8()
                .dimensions(),
            (101, 51)
        );
        send(&mut socket, json!({"type":"warmup_done"})).await;
        let sid = receive(&mut socket, "session_begin").await.fields["session_id"].clone();
        send(
            &mut socket,
            json!({"type":"session_ready", "session_id":sid}),
        )
        .await;
        let instruction = receive(&mut socket, "instruction").await.fields;
        assert_eq!(instruction["session_id"], sid);
        assert!(!instruction["text"].as_str().unwrap().is_empty());
        assert_eq!(instruction["frame_id"], 0);
        (socket, sid)
    }

    pub async fn ack(socket: &mut Socket, sid: &Value) -> Value {
        let obs = receive(socket, "obs").await;
        assert!(obs.frame.starts_with(&[255, 216]));
        let obs = obs.fields;
        assert_eq!(obs["session_id"], *sid);
        assert_eq!(obs["state"].as_array().unwrap().len(), 5);
        send(
            socket,
            json!({"type":"obs_ack","session_id":sid,
            "frame_id":obs["frame_id"],"observation_id":obs["observation_id"]}),
        )
        .await;
        obs
    }

    pub fn actions(obs: &Value, status: &str) -> Value {
        json!({
            "type":"actions","session_id":obs["session_id"],"read_frame_id":obs["frame_id"],
            "first_frame_id":obs["frame_id"].as_u64().unwrap()+2,"observation_id":obs["observation_id"],
            "rows":[[0.1,0.2,0,0,0],[0.3,0.4,1,0,0],[0.5,0.6,1,0,1],[0.7,0.8,0,1,-2]],
            "inference_ms":12.5,"step_status":status,
        })
    }

    pub async fn end(socket: &mut Socket, sid: &Value) {
        assert_eq!(
            receive(socket, "session_end").await.fields["session_id"],
            *sid
        );
        send(socket, json!({"type":"session_ended","session_id":sid})).await;
    }
}
