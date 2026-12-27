//! Text to speech with OpenAI's API (`/v1/audio/speech`), and the list of voices.
use crate::*;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use ocak_engine::audio::tts::{list_voices, pcm16, wav_header, TtsEngine};
use ocak_gguf::catalog::CatalogEntry;
use serde_json::json;
use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

/// Longest text of one request, in characters: more than an hour of speech.
const MAX_INPUT: usize = 100_000;

/// OpenAI's voice names that Kokoro has no voice of the same name for: they get the default voice.
const OPENAI_VOICES: [&str; 8] = ["ash", "ballad", "cedar", "coral", "marin", "sage", "shimmer", "verse"];

#[derive(serde::Deserialize)]
pub(crate) struct SpeechRequest {
    model: Option<String>,
    input: String,
    voice: Option<serde_json::Value>,
    speed: Option<f32>,
    response_format: Option<String>,
    /// Send a WAV file while it is being made (PCM always is).
    stream: Option<bool>,
    stream_format: Option<String>,
}

const NO_MODEL: &str = "no text-to-speech model in the models directories; Ocak speaks with Kokoro (ggml-org/Kokoro-82M-GGUF)";

/// The requested text-to-speech model, or the first one: OpenAI's names (`tts-1`) mean any. A model that is in the
/// catalog but is not a text-to-speech model is refused instead of speaking with another one.
fn tts_model(st: &AppState, name: Option<&str>) -> Result<CatalogEntry, (StatusCode, String)> {
    if let Some(found) = name.and_then(|m| st.find_model(m)) {
        if found.is_tts() {
            return Ok(found);
        }
        return Err((StatusCode::BAD_REQUEST, format!("`{}` is not a text-to-speech model", found.id)));
    }
    st.catalog()
        .iter()
        .find(|e| e.is_tts())
        .cloned()
        .ok_or_else(|| (StatusCode::NOT_FOUND, NO_MODEL.to_string()))
}

pub(crate) async fn audio_voices(State(st): State<Arc<AppState>>) -> Response {
    let Ok(entry) = tts_model(&st, None) else {
        return Json(json!({ "voices": [] })).into_response();
    };
    let names = tokio::task::spawn_blocking(move || list_voices(&entry.path))
        .await
        .unwrap_or_default();
    let voices: Vec<_> = names.iter().map(|n| json!({ "id": n, "name": n })).collect();
    Json(json!({ "voices": voices })).into_response()
}

pub(crate) async fn audio_speech(State(st): State<Arc<AppState>>, Json(req): Json<SpeechRequest>) -> Response {
    st.requests_total.fetch_add(1, Ordering::Relaxed);
    let bad = |m: String| oai_error(StatusCode::BAD_REQUEST, m);
    let entry = match tts_model(&st, req.model.as_deref()) {
        Ok(entry) => entry,
        Err((code, msg)) => return oai_error(code, msg),
    };
    if req.input.trim().is_empty() {
        return bad("`input` is empty".into());
    }
    if req.input.chars().count() > MAX_INPUT {
        return bad(format!("`input` is longer than {MAX_INPUT} characters"));
    }
    let speed = req.speed.unwrap_or(1.0);
    if !(0.25..=4.0).contains(&speed) {
        return bad("`speed` goes from 0.25 to 4".into());
    }
    if req.stream_format.as_deref().is_some_and(|f| f != "audio") {
        return bad("`stream_format` can only be `audio`".into());
    }
    let pcm = match req.response_format.as_deref().unwrap_or("wav") {
        "pcm" => true,
        // Many programs ask for MP3 without a choice. They play WAV too, and the content type says what it is.
        "wav" | "mp3" | "opus" | "aac" | "flac" => false,
        other => return bad(format!("response_format `{other}` is not known; Ocak sends wav or pcm")),
    };
    // A name, or OpenAI's `{"id": name}`.
    let voice = match &req.voice {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match v.as_str().or_else(|| v["id"].as_str()) {
            Some(v) => Some(v.to_string()),
            None => return bad("`voice` is not a name".into()),
        },
    };
    let stream = pcm || req.stream == Some(true) || req.stream_format.is_some();

    // The first message says whether it works: errors become a proper reply. When the client leaves, `rx` goes away
    // and the work stops after the current part.
    let (tx, mut rx) = mpsc::channel::<Result<Vec<f32>, (StatusCode, String)>>(4);
    tokio::task::spawn_blocking(move || {
        let failed = |code: StatusCode| move |e: String| (code, e);
        let res = st.with_tts(&entry, |tts| {
            let name = match voice.as_deref() {
                Some(v) if !OPENAI_VOICES.contains(&v) => match tts.find_voice(v) {
                    Some(v) => v,
                    None => {
                        let list = tts.voices().join(", ");
                        return Ok(Err(failed(StatusCode::BAD_REQUEST)(format!(
                            "there is no voice `{v}`; voices: {list}"
                        ))));
                    }
                },
                _ => tts.default_voice(),
            }
            .to_string();
            let spoken = tts.speak(&req.input, &name, speed, stream, |part| tx.blocking_send(Ok(part)).is_ok());
            Ok(spoken.map_err(|e| failed(StatusCode::BAD_REQUEST)(e.to_string())))
        });
        if let Err(e) = res.unwrap_or_else(|e| Err(failed(StatusCode::INTERNAL_SERVER_ERROR)(e))) {
            tracing::warn!(error = %e.1, "text to speech failed");
            let _ = tx.blocking_send(Err(e));
        }
    });
    let mut first = match rx.recv().await {
        Some(Ok(part)) => part,
        Some(Err((code, e))) => return oai_error(code, e),
        None => return bad("there is nothing to speak in `input`".into()),
    };
    let kind = if pcm {
        format!("audio/pcm;rate={};channels=1", TtsEngine::SAMPLE_RATE)
    } else {
        "audio/wav".to_string()
    };
    if !stream {
        while let Some(part) = rx.recv().await {
            match part {
                Ok(p) => first.extend(p),
                Err((code, e)) => return oai_error(code, e),
            }
        }
        return ([(header::CONTENT_TYPE, kind)], ocak_engine::audio::tts::wav(&first)).into_response();
    }
    let mut start = if pcm { Vec::new() } else { wav_header(None).to_vec() };
    start.extend(pcm16(&first));
    let (out, body) = mpsc::channel::<Result<Bytes, Infallible>>(4);
    tokio::spawn(async move {
        let mut next = Some(start);
        while let Some(b) = next {
            if out.send(Ok(b.into())).await.is_err() {
                break;
            }
            // An error in the middle can only end the sound; the log has it.
            next = rx.recv().await.and_then(Result::ok).map(|p| pcm16(&p));
        }
    });
    ([(header::CONTENT_TYPE, kind)], Body::from_stream(ReceiverStream::new(body))).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_like_openais_are_read() {
        let r = |s: &str| serde_json::from_str::<SpeechRequest>(s);
        let q = r(r#"{"model":"tts-1","input":"Hi","voice":"alloy","response_format":"mp3","instructions":"calm"}"#).unwrap();
        assert_eq!((q.input.as_str(), q.model.as_deref()), ("Hi", Some("tts-1")));
        assert!(r(r#"{"input":"Hi","voice":{"id":"af_heart"},"speed":1}"#).is_ok());
        assert!(r(r#"{"voice":"alloy"}"#).is_err());
    }
}
