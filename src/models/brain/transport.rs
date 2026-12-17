//! Shared transport for model streams. Dropping a stream drops its producer and socket.
use std::{future::Future, io, net::SocketAddr, time::Duration};

use futures::{
    FutureExt, SinkExt, StreamExt, TryStreamExt,
    io::{AsyncBufReadExt, AsyncReadExt},
    stream,
};
use reqwest::{
    Client, RequestBuilder,
    header::{CONTENT_TYPE, HeaderMap, HeaderValue},
};
use serde_json::Value;
use tokio::{net::TcpStream, sync::mpsc, time::sleep_until};
use tokio_tungstenite::{
    MaybeTlsStream, WebSocketStream, client_async_tls,
    tungstenite::{
        Error as WsError, Message, client::IntoClientRequest, error::ProtocolError,
        protocol::frame::coding::CloseCode,
    },
};
use url::Url;

use crate::models::{Ctx, ModelError, Output};

pub struct Events<T>(mpsc::Sender<Result<T, ModelError>>);

impl<T> Events<T> {
    pub async fn emit(&self, event: T) -> Result<(), ModelError> {
        self.0
            .send(Ok(event))
            .await
            .map_err(|_| ModelError::Cancelled)
    }
}

async fn scoped<T>(
    ctx: &Ctx,
    task: impl Future<Output = Result<T, ModelError>>,
) -> Result<T, ModelError> {
    tokio::select! {
        biased;
        _ = ctx.cancellation_token.cancelled() => Err(ModelError::Cancelled),
        _ = sleep_until(ctx.deadline) => Err(ModelError::DeadlineExceeded),
        result = task => result,
    }
}

pub fn output<T: Send + 'static, F>(ctx: Ctx, run: impl FnOnce(Events<T>) -> F) -> Output<T>
where
    F: Future<Output = Result<(), ModelError>> + Send + 'static,
{
    let (tx, rx) = mpsc::channel(8);
    let work = run(Events(tx.clone()));
    let driver = async move {
        if let Err(error) = work.await {
            let _ = tx.send(Err(error)).await;
        }
    }
    .fuse()
    .boxed();
    stream::try_unfold((ctx, rx, driver), |(ctx, mut rx, mut driver)| async move {
        let next = scoped(&ctx, async {
            tokio::select! {
                biased;
                item = rx.recv() => item,
                () = &mut driver => rx.recv().await,
            }
            .transpose()
        })
        .await?;
        Ok(next.map(|value| (value, (ctx, rx, driver))))
    })
    .boxed()
}

pub type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;

pub(in crate::models) async fn connect_tcp(url: &Url) -> io::Result<TcpStream> {
    let (preferred, other) = resolve_tcp(url).await?;
    connect_addresses(&preferred, &other).await
}

async fn resolve_tcp(url: &Url) -> io::Result<(Vec<SocketAddr>, Vec<SocketAddr>)> {
    let host = url
        .host_str()
        .ok_or(io::ErrorKind::InvalidInput)?
        .trim_matches(['[', ']']);
    let port = url
        .port_or_known_default()
        .ok_or(io::ErrorKind::InvalidInput)?;
    let mut addrs = tokio::net::lookup_host((host, port)).await?.peekable();
    let first = addrs
        .peek()
        .ok_or(io::ErrorKind::AddrNotAvailable)?
        .is_ipv4();
    Ok(addrs.partition(|addr| addr.is_ipv4() == first))
}

/// Don't wait for every IPv6 address to time out before trying IPv4, or vice versa.
async fn connect_addresses(
    preferred: &[SocketAddr],
    other: &[SocketAddr],
) -> io::Result<TcpStream> {
    let connect = TcpStream::connect(preferred);
    if other.is_empty() {
        return connect.await;
    }
    tokio::pin!(connect);
    tokio::select! {
        result = &mut connect => match result {
            Ok(socket) => Ok(socket),
            Err(_) => TcpStream::connect(other).await,
        },
        _ = tokio::time::sleep(Duration::from_millis(50)) => {
            let fallback = TcpStream::connect(other);
            tokio::pin!(fallback);
            futures::future::select_ok([connect, fallback]).await.map(|(socket, _)| socket)
        }
    }
}

#[derive(Clone, Debug)]
pub struct Transport {
    client: Client,
    base: Url,
    headers: HeaderMap,
}

pub fn parse_endpoint(endpoint: &str) -> Result<Url, ModelError> {
    let base =
        Url::parse(endpoint).map_err(|_| ModelError::Config("Invalid model endpoint".into()))?;
    if !matches!(base.scheme(), "http" | "https" | "ws" | "wss")
        || !base.username().is_empty()
        || base.password().is_some()
        || base.query().is_some()
        || base.fragment().is_some()
    {
        return Err(ModelError::Config(
            "Expected an HTTP or WebSocket base URL without credentials, query or fragment".into(),
        ));
    }
    Ok(base)
}

impl Transport {
    pub fn new(
        endpoint: &str,
        key: Option<&str>,
        header: &'static str,
    ) -> Result<Self, ModelError> {
        let base = parse_endpoint(endpoint)?;
        let mut headers = HeaderMap::new();
        if let Some(key) = key {
            let raw = if header == "authorization" {
                format!("Bearer {key}")
            } else {
                key.to_owned()
            };
            let mut value = HeaderValue::from_str(&raw)
                .map_err(|_| ModelError::Config("Invalid API key format".into()))?;
            value.set_sensitive(true);
            headers.insert(header, value);
        }
        let client = Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .tcp_nodelay(true)
            .build()
            .map_err(|_| ModelError::Transport("Cannot initialize HTTP client".into()))?;
        Ok(Self {
            client,
            base,
            headers,
        })
    }

    pub fn websocket(&self) -> bool {
        matches!(self.base.scheme(), "ws" | "wss")
    }

    fn url(&self, path: &str) -> String {
        let base = self.base.as_str().trim_end_matches('/');
        if path.is_empty() || self.base.path().trim_end_matches('/').ends_with(path) {
            base.to_owned()
        } else {
            format!("{base}{path}")
        }
    }

    pub fn post(&self, path: &str) -> RequestBuilder {
        self.client
            .post(self.url(path))
            .headers(self.headers.clone())
    }

    pub async fn connect(&self, path: &str) -> Result<Socket, ModelError> {
        self.connect_with_retry(path, false).await
    }

    pub(in crate::models) async fn connect_with_retry(
        &self,
        path: &str,
        retry_once: bool,
    ) -> Result<Socket, ModelError> {
        let url = self.url(path);
        let mut retry = retry_once;
        loop {
            let mut request = url
                .as_str()
                .into_client_request()
                .map_err(|_| ModelError::Config("Invalid WebSocket endpoint".into()))?;
            request.headers_mut().extend(self.headers.clone());
            let (preferred, other) = resolve_tcp(&self.base).await.map_err(|_| {
                ModelError::Transport("DNS lookup failed for WebSocket endpoint".into())
            })?;
            let socket = connect_addresses(&preferred, &other)
                .await
                .map_err(|_| ModelError::Transport("Cannot reach WebSocket endpoint".into()))?;
            let _ = socket.set_nodelay(true);
            let error = match client_async_tls(request, socket).await {
                Ok((socket, _)) => return Ok(socket),
                Err(error) => error,
            };
            let (message, retryable) = handshake_error(error);
            if !retry || !retryable {
                return Err(ModelError::Transport(message));
            }
            retry = false;
            tokio::time::sleep(Duration::from_millis(400)).await;
        }
    }
}

fn handshake_error(error: WsError) -> (String, bool) {
    if let WsError::Http(response) = error {
        let code = response.status().as_u16();
        let message = match code {
            401 | 403 => format!("WebSocket handshake rejected (HTTP {code}). Check your API key."),
            _ => format!("WebSocket handshake failed (HTTP {code})"),
        };
        return (message, code == 503);
    }
    let reset = match error {
        WsError::Io(error) => matches!(
            error.kind(),
            io::ErrorKind::ConnectionReset
                | io::ErrorKind::ConnectionAborted
                | io::ErrorKind::UnexpectedEof
        ),
        WsError::ConnectionClosed
        | WsError::Protocol(ProtocolError::ResetWithoutClosingHandshake) => true,
        _ => false,
    };
    let message = if reset {
        "WebSocket connection was reset before handshake completed"
    } else {
        "WebSocket handshake failed"
    };
    (message.into(), reset)
}

pub fn invalid_response() -> ModelError {
    ModelError::Protocol("Malformed model event".into())
}

// Treat even the provider's code and type as untrusted. Reject the entire
// field instead of truncating a credential or URL into a plausible label.
fn error_label(value: &Value) -> Option<String> {
    if value.is_i64() || value.is_u64() {
        return Some(value.to_string());
    }
    let label = value.as_str()?;
    if label.len() > 48
        || label == "error"
        || !label.starts_with(|c: char| c.is_ascii_alphabetic())
        || !label
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.'))
        || (label.len() >= 16 && label.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        return None;
    }
    let lower = label.to_ascii_lowercase();
    if [
        "token",
        "key",
        "secret",
        "bearer",
        "password",
        "credential",
        "auth",
        "sk_",
    ]
    .iter()
    .any(|s| lower.contains(s))
    {
        return None;
    }
    Some(label.to_owned())
}

pub(super) fn provider_message(prefix: &str, error: &Value) -> String {
    match error_label(&error["code"]).or_else(|| error_label(&error["type"])) {
        Some(label) => format!("{prefix} ({label})"),
        None => prefix.to_owned(),
    }
}

fn check_error(value: &Value, prefix: &str) -> Result<(), ModelError> {
    let error = if !value["error"].is_null() {
        &value["error"]
    } else if value["type"] == "error" {
        value
    } else {
        return Ok(());
    };
    Err(ModelError::Protocol(provider_message(prefix, error)))
}

async fn http_error(response: reqwest::Response) -> ModelError {
    let code = response.status().as_u16();
    let status = format!("HTTP {code}");
    // The transcription streaming probe matches these exact strings to retry.
    if matches!(code, 400 | 422 | 501) && response.url().path().ends_with("/audio/transcriptions") {
        return ModelError::Transport(status);
    }
    let mut body = Vec::new();
    let mut reader = response
        .bytes_stream()
        .map_err(io::Error::other)
        .into_async_read()
        .take(4096);
    if reader.read_to_end(&mut body).await.is_ok()
        && let Ok(value) = serde_json::from_slice::<Value>(&body)
    {
        return ModelError::Transport(provider_message(&status, &value["error"]));
    }
    ModelError::Transport(status)
}

fn ws_error(_: WsError) -> ModelError {
    ModelError::Transport("WebSocket connection failed".into())
}

pub async fn send(socket: &mut Socket, value: Value) -> Result<(), ModelError> {
    send_raw(socket, value.to_string()).await
}

pub async fn send_raw(socket: &mut Socket, text: String) -> Result<(), ModelError> {
    socket.send(Message::text(text)).await.map_err(ws_error)
}

pub async fn receive(socket: &mut Socket) -> Result<Option<Value>, ModelError> {
    while let Some(message) = socket.next().await {
        match message.map_err(ws_error)? {
            Message::Close(Some(frame)) if frame.code != CloseCode::Normal => {
                let code = u16::from(frame.code);
                return Err(ModelError::Transport(format!(
                    "WebSocket closed with code {code}"
                )));
            }
            Message::Close(_) => return Ok(None),
            Message::Ping(_) => socket.flush().await.map_err(ws_error)?,
            msg if msg.is_text() || msg.is_binary() => {
                let value: Value =
                    serde_json::from_slice(&msg.into_data()).map_err(|_| invalid_response())?;
                check_error(&value, "Provider rejected the request")?;
                return Ok(Some(value));
            }
            _ => {}
        }
    }
    Ok(None)
}

/// SSE data records, newline-delimited JSON or a single JSON response. The UTF-8
/// decoder sees complete lines even when a network chunk splits a code point.
pub struct Records {
    lines: stream::BoxStream<'static, io::Result<String>>,
    single: bool,
    pub done: bool,
}

impl Records {
    pub async fn send(request: RequestBuilder) -> Result<Self, ModelError> {
        let response = request
            .send()
            .await
            .map_err(|_| ModelError::Transport("HTTP request failed".into()))?;
        if !response.status().is_success() {
            return Err(http_error(response).await);
        }
        let single = response
            .headers()
            .get(CONTENT_TYPE)
            .is_some_and(|v| v.as_bytes().starts_with(b"application/json"));
        let reader = response
            .bytes_stream()
            .map_err(io::Error::other)
            .into_async_read();
        let lines = futures::io::BufReader::new(reader).lines().boxed();
        Ok(Self {
            lines,
            single,
            done: false,
        })
    }

    pub async fn next(&mut self) -> Result<Option<Value>, ModelError> {
        if self.done {
            return Ok(None);
        }
        let mut data = String::new();
        while let Some(line) = self.lines.next().await {
            let line = line.map_err(|_| ModelError::Transport("HTTP stream interrupted".into()))?;
            if self.single {
                data.push_str(&line);
                data.push('\n');
            } else if line.is_empty() {
                if !data.trim().is_empty() {
                    break;
                }
                data.clear();
            } else if let Some(field) = line.strip_prefix("data:") {
                data.push_str(field.trim_start());
                data.push('\n');
            } else if line.starts_with([':', ' '])
                || line.starts_with("event:")
                || line.starts_with("id:")
                || line.starts_with("retry:")
            {
                continue;
            } else {
                data = line;
                break;
            }
        }
        let data = data.trim();
        if data == "[DONE]" {
            self.done = true;
            return Ok(None);
        }
        if data.is_empty() {
            return Ok(None);
        }
        let value: Value = serde_json::from_str(data).map_err(|_| invalid_response())?;
        check_error(&value, "Provider reported an error")?;
        Ok(Some(value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_redacts_http_and_websocket_headers() {
        for header in ["authorization", "x-goog-api-key", "x-api-key"] {
            let client = Transport::new(
                "https://example.test",
                Some("not-a-real-credential"),
                header,
            )
            .unwrap();
            assert!(!format!("{client:?}").contains("not-a-real-credential"));
        }
    }
}
