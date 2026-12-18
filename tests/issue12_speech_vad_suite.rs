use std::{sync::Arc, time::Duration};

use deskdive::models::{Ctx, ProfileConfig, Speech, SpeechEvent, speech};
use futures::{StreamExt, TryStreamExt, channel::mpsc::unbounded, stream};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::TcpListener,
    time::Instant,
};

const BLOCK: usize = 320;
const PAUSE: usize = 20 * BLOCK;

fn context() -> Ctx {
    Ctx {
        session_id: "mic".into(),
        generation_id: 1,
        deadline: Instant::now() + Duration::from_secs(5),
        cancellation_token: Default::default(),
    }
}

async fn local_base() -> (Arc<dyn Speech>, TcpListener) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let profile = ProfileConfig {
        adapter: "openai-stt".into(),
        model: Some("base".into()),
        endpoint: Some(format!("http://{}/v1", listener.local_addr().unwrap())),
        api_key_env: None,
        thinking: None,
        reasoning_effort: None,
        voice: None,
    };
    (speech::build(&profile, None).unwrap(), listener)
}

async fn reply(listener: &TcpListener, streaming: bool, status: &str, json: &str) -> Vec<i16> {
    let mut socket = BufReader::new(listener.accept().await.unwrap().0);
    let mut header = String::new();
    while !header.ends_with("\r\n\r\n") {
        assert_ne!(socket.read_line(&mut header).await.unwrap(), 0);
    }
    assert!(header.starts_with("POST /v1/audio/transcriptions "));
    let size = header
        .lines()
        .find_map(|line| line.strip_prefix("content-length: "))
        .unwrap()
        .parse()
        .unwrap();
    let mut body = vec![0; size];
    socket.read_exact(&mut body).await.unwrap();
    let start = body.windows(4).position(|w| w == b"RIFF").unwrap();
    let fields = std::str::from_utf8(&body[..start]).unwrap();
    assert!(fields.contains("name=\"model\"\r\n\r\nbase\r\n"));
    if streaming {
        assert!(fields.contains("name=\"stream\"\r\n\r\ntrue\r\n"));
    } else {
        assert!(!fields.contains("name=\"stream\""));
    }
    let response = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{json}",
        json.len()
    );
    socket
        .get_mut()
        .write_all(response.as_bytes())
        .await
        .unwrap();
    let wav = &body[start..];
    let len = u32::from_le_bytes(wav[40..44].try_into().unwrap()) as usize;
    wav[44..44 + len]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&s| i16::from_le_bytes(s))
        .collect()
}

// Three tones with a combined RMS of 189 and a peak of 441, as on the MacBook mic.
fn ambient() -> Vec<i16> {
    (0..BLOCK)
        .map(|i| {
            let t = std::f64::consts::TAU * i as f64 / BLOCK as f64;
            (207.0 * (3.0 * t).cos() + 143.0 * (7.0 * t).cos() + 91.0 * (31.0 * t).cos()).round()
                as i16
        })
        .collect()
}

fn speech_clip() -> Vec<i16> {
    (0..BLOCK * 12)
        .map(|i| (4417.0 * (std::f64::consts::TAU * i as f64 / 80.0).cos()).round() as i16)
        .collect()
}

#[tokio::test]
async fn cold_start_at_502_rms_stays_idle_for_a_minute_then_detects_speech() {
    let (stt, listener) = local_base().await;
    let noise: Vec<_> = ambient()
        .iter()
        .map(|&s| (f32::from(s) * 2.65).round() as i16)
        .collect();
    let minute = noise.repeat(60 * 50);
    let mut idle = stt.open(context(), stream::iter([minute.clone()]).boxed());
    tokio::select! {
        event = idle.try_next() => assert_eq!(event.unwrap(), None),
        _ = listener.accept() => panic!("ambient noise triggered an upload"),
    }

    let server =
        tokio::spawn(async move { reply(&listener, true, "200 OK", r#"{"text":"hello"}"#).await });
    let voice = speech_clip();
    let pcm = stream::iter([minute, voice.clone(), noise.repeat(20)]).chain(stream::pending());
    let events = stt
        .open(context(), pcm.boxed())
        .take(3)
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(events, transcript("hello"));
    let wav = server.await.unwrap();
    assert!(wav.len() <= 3 * BLOCK + voice.len() + PAUSE);
    assert!(wav.ends_with(&[voice, noise.repeat(20)].concat()));
}

#[tokio::test]
async fn noisy_mic_uploads_after_400_ms_and_stays_idle_without_eof() {
    let (stt, listener) = local_base().await;
    let server =
        tokio::spawn(async move { reply(&listener, true, "200 OK", r#"{"text":"hello"}"#).await });
    let (mic, pcm) = unbounded();
    let mut events = stt.open(context(), pcm.boxed());
    let noise = ambient();
    let attack = vec![300; BLOCK];
    let voice = speech_clip();
    mic.unbounded_send(noise.repeat(50)).unwrap();
    mic.unbounded_send(attack.clone()).unwrap();
    mic.unbounded_send(voice[..BLOCK].to_vec()).unwrap();
    mic.unbounded_send(voice[BLOCK..2 * BLOCK].to_vec())
        .unwrap();
    assert_eq!(
        events.try_next().await.unwrap(),
        Some(SpeechEvent::SpeechStarted)
    );
    mic.unbounded_send(voice[2 * BLOCK..].to_vec()).unwrap();
    mic.unbounded_send(noise.repeat(20)).unwrap();
    assert_eq!(
        events.try_next().await.unwrap(),
        Some(SpeechEvent::Final("hello".into()))
    );
    assert_eq!(
        events.try_next().await.unwrap(),
        Some(SpeechEvent::SpeechEnded)
    );
    let wav = server.await.unwrap();
    assert!(wav.ends_with(&[attack, voice, noise.repeat(20)].concat()));
    assert!(wav.len() <= (3 + 12) * BLOCK + PAUSE);
    mic.unbounded_send(noise.repeat(100)).unwrap();
    drop(mic);
    assert_eq!(events.try_next().await.unwrap(), None);
}

#[tokio::test]
async fn ambient_and_one_loud_block_do_not_interrupt_a_turn() {
    let (stt, _listener) = local_base().await;
    let noise = ambient();
    let pcm = stream::iter([noise.repeat(25), vec![4417; BLOCK], noise.repeat(25)]);
    let mut events = stt.open(context(), pcm.boxed());
    assert_eq!(events.try_next().await.unwrap(), None);
}

#[tokio::test]
async fn packet_size_does_not_turn_a_single_spike_into_speech_or_clip_a_short_burst() {
    let noise = ambient();
    let burst = [vec![1, 2, 1024], vec![0; PAUSE]].concat();
    let clip = [
        noise.repeat(25),
        vec![4417; BLOCK],
        noise.repeat(25),
        vec![0; BLOCK],
        burst.clone(),
    ]
    .concat();
    for size in [320, 160, 113] {
        let (stt, listener) = local_base().await;
        let server =
            tokio::spawn(async move { reply(&listener, true, "200 OK", r#"{"text":"go"}"#).await });
        let frames: Vec<_> = clip.chunks(size).map(<[_]>::to_vec).collect();
        let mut events = stt.open(context(), stream::iter(frames).boxed());
        for event in transcript("go") {
            assert_eq!(events.try_next().await.unwrap(), Some(event));
        }
        let wav = server.await.unwrap();
        assert_eq!(wav.len(), burst.len(), "packet size {size}");
        assert_eq!(wav, burst);
        assert_eq!(events.try_next().await.unwrap(), None);
    }
}

#[tokio::test]
async fn learned_floor_rejects_a_rise_in_noise_but_holds_quieter_speech() {
    let (stt, listener) = local_base().await;
    let server =
        tokio::spawn(async move { reply(&listener, true, "200 OK", r#"{"text":"hello"}"#).await });
    // At a floor near 300, 750 is too low to start a turn but loud enough
    // to sustain one, even after a second of much louder speech.
    let voice = [vec![2200; 50 * BLOCK], vec![750; 25 * BLOCK]].concat();
    let pcm = stream::iter([
        vec![300; 60 * BLOCK],
        vec![750; 2 * BLOCK],
        vec![300; 30 * BLOCK],
        voice.clone(),
        vec![300; PAUSE],
    ])
    .chain(stream::pending());
    let events = stt
        .open(context(), pcm.boxed())
        .take(3)
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(events, transcript("hello"));
    let wav = server.await.unwrap();
    assert!(wav.ends_with(&[voice, vec![300; PAUSE]].concat()));
    assert!(wav.len() <= (3 + 75) * BLOCK + PAUSE);
}

fn transcript(text: &str) -> [SpeechEvent; 3] {
    [
        SpeechEvent::SpeechStarted,
        SpeechEvent::Final(text.into()),
        SpeechEvent::SpeechEnded,
    ]
}

#[tokio::test]
async fn short_burst_on_digital_silence_keeps_its_attack_and_does_not_restart_on_noise() {
    let (stt, listener) = local_base().await;
    let server =
        tokio::spawn(async move { reply(&listener, true, "200 OK", r#"{"text":"go"}"#).await });
    let (mic, pcm) = unbounded();
    let mut events = stt.open(context(), pcm.boxed());
    // The same input as whisper_flushes_at_a_pause_without_waiting_for_microphone_eof,
    // with the burst and its zero padding delivered in one frame.
    let clip = [vec![0; BLOCK], vec![1, 2, 1024], vec![0; PAUSE]].concat();
    mic.unbounded_send(clip).unwrap();
    for event in transcript("go") {
        assert_eq!(events.try_next().await.unwrap(), Some(event));
    }
    let wav = server.await.unwrap();
    assert_eq!(&wav[..3], &[1, 2, 1024]);
    assert_eq!(&wav[3..], &[0; PAUSE]);
    mic.unbounded_send(ambient().repeat(50)).unwrap();
    drop(mic);
    assert_eq!(events.try_next().await.unwrap(), None);
}

#[tokio::test]
async fn continuous_speech_flushes_at_30_seconds_and_the_partial_block_at_eof() {
    let (stt, listener) = local_base().await;
    let server = tokio::spawn(async move {
        let first = reply(&listener, true, "200 OK", r#"{"text":"long"}"#).await;
        let tail = reply(&listener, true, "200 OK", r#"{"text":"end"}"#).await;
        (first, tail)
    });
    let limit = 30 * 16_000;
    let (mic, pcm) = unbounded();
    let mut events = stt.open(context(), pcm.boxed());
    mic.unbounded_send(vec![1024; 17]).unwrap();
    mic.unbounded_send([vec![1024; limit - 17], vec![400; 17]].concat())
        .unwrap();
    for event in transcript("long") {
        assert_eq!(events.try_next().await.unwrap(), Some(event));
    }
    drop(mic);
    let rest = events.try_collect::<Vec<_>>().await.unwrap();
    assert_eq!(
        rest,
        [SpeechEvent::Final("end".into()), SpeechEvent::SpeechEnded]
    );
    let (first, tail) = server.await.unwrap();
    assert_eq!(first, vec![1024; limit]);
    assert_eq!(tail, [400; 17]);
}

#[tokio::test]
async fn rollover_keeps_quieter_speech_without_a_second_start() {
    let (stt, listener) = local_base().await;
    let server = tokio::spawn(async move {
        let first = reply(&listener, true, "200 OK", r#"{"text":"first"}"#).await;
        let second = reply(&listener, true, "200 OK", r#"{"text":"tail"}"#).await;
        (first, second)
    });
    let pcm = stream::iter([vec![1024; 480_000], vec![400; 8_000], vec![0; PAUSE]])
        .chain(stream::pending());
    let events = stt
        .open(context(), pcm.boxed())
        .take(5)
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(
        events,
        [
            SpeechEvent::SpeechStarted,
            SpeechEvent::Final("first".into()),
            SpeechEvent::SpeechEnded,
            SpeechEvent::Final("tail".into()),
            SpeechEvent::SpeechEnded,
        ]
    );
    let (first, second) = server.await.unwrap();
    assert_eq!(first, vec![1024; 480_000]);
    assert_eq!(second, [vec![400; 8_000], vec![0; PAUSE]].concat());
}

#[tokio::test]
async fn a_pause_across_rollover_does_not_upload_a_silence_only_wav() {
    let (stt, listener) = local_base().await;
    let server = tokio::spawn(async move {
        let wav = reply(&listener, true, "200 OK", r#"{"text":"done"}"#).await;
        (listener, wav)
    });
    let pcm = stream::iter([vec![1024; 480_000 - PAUSE / 2], vec![0; PAUSE]]);
    let mut events = stt.open(context(), pcm.boxed());
    for event in transcript("done") {
        assert_eq!(events.try_next().await.unwrap(), Some(event));
    }
    let (listener, wav) = server.await.unwrap();
    assert_eq!(wav.len(), 480_000);
    tokio::select! {
        event = events.try_next() => assert_eq!(event.unwrap(), None),
        _ = listener.accept() => panic!("the second half of the pause triggered an upload"),
    }
}

#[tokio::test]
async fn base_retries_the_same_wav_and_remembers_only_the_successful_fallback() {
    for status in [
        "400 Bad Request",
        "422 Unprocessable Content",
        "501 Not Implemented",
    ] {
        let (stt, listener) = local_base().await;
        let server = tokio::spawn(async move {
            let first = reply(&listener, true, status, r#"{"error":"unsupported stream"}"#).await;
            let retry = reply(&listener, false, "200 OK", r#"{"text":"one"}"#).await;
            let second = reply(&listener, false, "200 OK", r#"{"text":"two"}"#).await;
            assert_eq!(first, retry);
            assert_eq!(first, [1024]);
            assert_eq!(second, [-1024]);
        });
        for (sample, text) in [(1024, "one"), (-1024, "two")] {
            let events = stt
                .open(context(), stream::iter([vec![sample]]).boxed())
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            assert_eq!(events, transcript(text));
        }
        server.await.unwrap();
    }
}

#[tokio::test]
async fn base_accepts_plain_json_without_retry_or_disabling_streaming() {
    let (stt, listener) = local_base().await;
    let server = tokio::spawn(async move {
        reply(&listener, true, "200 OK", r#"{"text": "one"}"#).await;
        reply(&listener, true, "200 OK", r#"{"text": "two"}"#).await;
    });
    let pcm = stream::iter([vec![1024; 2 * BLOCK], vec![0; PAUSE], vec![2048]]);
    let events = stt
        .open(context(), pcm.boxed())
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(events, [transcript("one"), transcript("two")].concat());
    server.await.unwrap();
}

#[tokio::test]
async fn short_100ms_warm_up_at_502_rms_segments_speech_at_400ms_pause() {
    let (stt, listener) = local_base().await;
    let noise: Vec<_> = ambient()
        .iter()
        .map(|&s| (f32::from(s) * 2.65).round() as i16)
        .collect();
    let warm_up = noise.repeat(5); // 100 ms at ~502 RMS
    let short_speech = vec![2200; 2 * BLOCK]; // 40 ms
    let trailing = noise.repeat(25); // 500 ms at ~502 RMS
    let server =
        tokio::spawn(async move { reply(&listener, true, "200 OK", r#"{"text":"quick"}"#).await });
    let pcm = stream::iter([warm_up, short_speech.clone(), trailing]).chain(stream::pending());
    let events = tokio::time::timeout(
        Duration::from_secs(2),
        stt.open(context(), pcm.boxed())
            .take(3)
            .try_collect::<Vec<_>>(),
    )
    .await
    .expect("VAD must release on 502 RMS noise within 400ms instead of hitting 30s limit")
    .unwrap();
    assert_eq!(events, transcript("quick"));
    let wav = server.await.unwrap();
    assert!(wav.len() <= 3 * BLOCK + short_speech.len() + PAUSE + 5 * BLOCK);
}
