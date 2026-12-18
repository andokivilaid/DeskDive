use std::{
    io,
    path::{Path, PathBuf},
    process::{ExitStatus, Stdio},
    sync::Mutex,
    time::Duration,
};

use futures::{FutureExt, future::Shared};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{Child, Command},
    task::AbortHandle,
    time::timeout,
};
use tokio_util::sync::CancellationToken;

use super::*;

pub struct LinuxAudio {
    arecord: PathBuf,
    aplay: PathBuf,
    output: Mutex<Output>,
}

#[derive(Default)]
struct Output {
    generation: u64,
    current: Option<Arc<Session>>,
}

/// A contiguous burst of audio shares a single aplay process. Cancellation
/// never waits behind the data channel, even when the child's pipe is full.
struct Session {
    tx: mpsc::Sender<Pcm>,
    stop: CancellationToken,
    worker: AbortHandle,
    completion: Shared<BoxFuture<'static, Result<(), String>>>,
}

impl Default for LinuxAudio {
    fn default() -> Self {
        Self::new()
    }
}

impl LinuxAudio {
    pub fn new() -> Self {
        Self::with_programs("arecord", "aplay")
    }

    /// Supply executable paths without changing PATH or invoking a shell.
    pub fn with_programs(arecord: impl Into<PathBuf>, aplay: impl Into<PathBuf>) -> Self {
        Self {
            arecord: arecord.into(),
            aplay: aplay.into(),
            output: Mutex::default(),
        }
    }

    async fn finish(&self, session: Arc<Session>) -> Result<(), AudioError> {
        let result = session.completion.clone().await;
        let mut output = self.output.lock().unwrap();
        if output
            .current
            .as_ref()
            .is_some_and(|active| Arc::ptr_eq(active, &session))
        {
            output.current = None;
        }
        result.map_err(AudioError::Playback)
    }
}

impl Drop for LinuxAudio {
    fn drop(&mut self) {
        if let Some(session) = &self.output.get_mut().unwrap().current {
            session.stop.cancel();
        }
    }
}

impl AudioBackend for LinuxAudio {
    fn capture_16k(&self) -> BoxStream<'static, Result<Pcm, AudioError>> {
        let (tx, rx) = mpsc::channel(CAPTURE_QUEUE_DEPTH);
        let program = self.arecord.clone();
        tokio::spawn(async move {
            if let Err(error) = capture(&program, &tx).await {
                let _ = tx.send(Err(error)).await;
            }
        });
        capture_stream(rx)
    }

    fn play_24k(&self, mut pcm: Pcm) -> BoxFuture<'_, Result<(), AudioError>> {
        let generation = self.output.lock().unwrap().generation;
        Box::pin(async move {
            while !pcm.is_empty() {
                let session = {
                    let mut output = self.output.lock().unwrap();
                    if generation != output.generation {
                        return Ok(());
                    }
                    let Some(active) = &output.current else {
                        output.current = Some(Arc::new(Session::start(&self.aplay, pcm)?));
                        return Ok(());
                    };
                    active.clone()
                };
                if !session.stop.is_cancelled() {
                    match session.tx.send(pcm).await {
                        Ok(()) => return Ok(()),
                        Err(error) => pcm = error.0,
                    }
                }
                // EOF was already sent. Wait for the device to drain before
                // opening a new process, unless a flush invalidated this frame.
                self.finish(session).await?;
            }
            Ok(())
        })
    }

    fn flush_playback(&self) -> BoxFuture<'_, Result<(), AudioError>> {
        Box::pin(async {
            let session = {
                let mut output = self.output.lock().unwrap();
                output.generation += 1;
                let Some(active) = &output.current else {
                    return Ok(());
                };
                active.stop.cancel();
                active.clone()
            };
            self.finish(session).await
        })
    }

    fn is_playing(&self) -> bool {
        self.output
            .lock()
            .unwrap()
            .current
            .as_ref()
            .is_some_and(|s| !s.worker.is_finished())
    }
}

fn command(program: &Path, rate: &str) -> Command {
    let mut cmd = Command::new(program);
    cmd.args(["-f", "S16_LE", "-r", rate, "-c", "1", "-t", "raw"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    cmd
}

fn unavailable(program: &Path, error: io::Error) -> AudioError {
    AudioError::Unavailable(format!("{}: {error}", program.display()))
}

fn check_exit(status: ExitStatus) -> io::Result<()> {
    if status.success() {
        Ok(())
    } else {
        Err(io::Error::other(status.to_string()))
    }
}

async fn capture(
    program: &Path,
    tx: &mpsc::Sender<Result<Pcm, AudioError>>,
) -> Result<(), AudioError> {
    let mut child = command(program, "16000")
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|err| unavailable(program, err))?;
    // Dropping a capture stream must also interrupt a read from a silent device.
    let result = tokio::select! {
        _ = tx.closed() => Ok(()),
        result = read_frames(&mut child, tx) => {
            result.map_err(|err| AudioError::Capture(err.to_string()))
        }
    };
    if child.id().is_some() {
        let _ = child.kill().await;
    }
    result
}

async fn read_frames(
    child: &mut Child,
    tx: &mpsc::Sender<Result<Pcm, AudioError>>,
) -> io::Result<()> {
    let mut stdout = child.stdout.take().unwrap();
    let mut frame = [0; CAPTURE_SAMPLES * 2];
    let mut filled = 0;
    loop {
        let read = stdout.read(&mut frame[filled..]).await?;
        filled += read;
        if filled == frame.len() || read == 0 {
            if filled >= 2 {
                let samples = frame[..filled]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|bytes| i16::from_le_bytes(*bytes))
                    .collect();
                tx.send(Ok(samples))
                    .await
                    .map_err(|_| io::ErrorKind::BrokenPipe)?;
            }
            if read == 0 {
                if !filled.is_multiple_of(2) {
                    return Err(io::ErrorKind::UnexpectedEof.into());
                }
                return check_exit(child.wait().await?);
            }
            filled = 0;
        }
    }
}

impl Session {
    fn start(program: &Path, first: Pcm) -> Result<Self, AudioError> {
        let mut child = command(program, "24000")
            .stdin(Stdio::piped())
            .spawn()
            .map_err(|err| unavailable(program, err))?;
        let (tx, rx) = mpsc::channel(QUEUE_DEPTH);
        let stop = CancellationToken::new();
        let cancelled = stop.clone();
        let task = tokio::spawn(async move {
            tokio::select! {
                biased;
                _ = cancelled.cancelled() => child.kill().await,
                result = write_frames(&mut child, first, rx) => {
                    if result.is_err() && child.id().is_some() {
                        let _ = child.kill().await;
                    }
                    result
                }
            }
        });
        let worker = task.abort_handle();
        let completion = async move {
            task.await
                .map_err(|err| err.to_string())?
                .map_err(|err| err.to_string())
        }
        .boxed()
        .shared();
        Ok(Self {
            tx,
            stop,
            worker,
            completion,
        })
    }
}

async fn write_frames(
    child: &mut Child,
    mut frame: Pcm,
    mut rx: mpsc::Receiver<Pcm>,
) -> io::Result<()> {
    // Allow two 20 ms packet intervals before signalling EOF to aplay.
    const IDLE: Duration = Duration::from_millis(40);
    // Keep the pipe in Child until a normal EOF. Cancelling this future must
    // signal the player before closing its pipe can trigger a device drain.
    let stdin = child.stdin.as_mut().unwrap();
    let mut buffer = [0; 4096];
    loop {
        for samples in frame.chunks(buffer.len() / 2) {
            for (sample, bytes) in samples.iter().zip(buffer.as_chunks_mut::<2>().0.iter_mut()) {
                *bytes = sample.to_le_bytes();
            }
            stdin.write_all(&buffer[..samples.len() * 2]).await?;
        }
        frame = match timeout(IDLE, rx.recv()).await {
            Ok(Some(next)) => next,
            Ok(None) => break,
            Err(_) => {
                // A sender may have committed a packet between timeout and close.
                rx.close();
                let Some(next) = rx.recv().await else { break };
                next
            }
        };
    }
    drop(child.stdin.take());
    check_exit(child.wait().await?)
}
