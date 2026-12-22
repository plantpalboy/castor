//! Backend-agnostic engine wire contract: URL discovery and the live
//! [`EngineProfile`] fingerprint.
//!
//! The client always speaks one OpenAI-compatible wire contract — standard
//! `/v1/chat/completions` with an optional top-level `reasoning_effort`, SSE
//! streams that accept both `data: [DONE]` and a clean HTTP EOF, and a
//! universal readiness probe (`/health` 200-ok or `/v1/models` model list).
//! There is no engine-product branching anywhere: the profile records only
//! wire-observed evidence (`engine_version`, KV-cache facts from `/metrics`)
//! and whether a `launch_command` is configured.

use serde_json::Value;

use crate::config::Config;

/// Join an API-relative endpoint while preserving an optional server prefix.
#[cfg(feature = "mcp")]
pub(crate) fn api_url(config: &Config, endpoint: &str) -> Result<String, String> {
    let base = config
        .base_url
        .as_deref()
        .ok_or("missing base_url in config")?;
    let url = reqwest::Url::parse(&format!("{}/", base.trim_end_matches('/')))
        .map_err(|e| format!("invalid base_url: {e}"))?;
    if !matches!(url.scheme(), "http" | "https")
        || url.host_str().is_none()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err("base_url must be an HTTP(S) API URL without query or fragment".into());
    }
    url.join(endpoint)
        .map(|u| u.to_string())
        .map_err(|e| e.to_string())
}

/// The server root of the configured base URL: a TRAILING `/v1` path segment
/// is stripped, leaving the scheme + host + port. Interior `/v1` substrings
/// (e.g. `/v1.5/chat` or `/v1chat`) are never touched — only the exact final
/// path segment counts.
///
/// Engines commonly expose `/version`, `/health`, and `/metrics` at the root
/// while their OpenAI API lives under `/v1`; candidates are probed in order
/// until one matches.
pub(crate) fn server_root(base_url: &str) -> Option<String> {
    let base = base_url.trim_end_matches('/');
    if let Some(stripped) = base.strip_suffix("/v1") {
        // `/v1` is a complete trailing path segment when what precedes it is
        // a path separator (or nothing at all). An interior occurrence such
        // as `…/api/v1.5` never reaches `strip_suffix`, and a glued suffix
        // like `…/v1x` is excluded by the suffix match itself.
        return Some(stripped.to_string());
    }
    let parsed = reqwest::Url::parse(base).ok()?;
    let mut root = parsed.clone();
    root.set_path("");
    root.set_query(None);
    root.set_fragment(None);
    // `Url::to_string` renders an empty path as a trailing `/`; strip it so
    // the root is bare scheme + host + port.
    let mut out = root.to_string();
    while out.ends_with('/') {
        out.pop();
    }
    Some(out)
}

/// Candidate URLs for the `/models` probe (OpenAI convention).
fn models_candidates(config: &Config) -> Vec<String> {
    let base = match config
        .base_url
        .as_deref()
        .map(|b| b.trim_end_matches('/'))
        .filter(|b| !b.is_empty())
    {
        Some(b) => b.to_string(),
        None => return Vec::new(),
    };
    vec![format!("{base}/models")]
}

/// Candidate URLs for the `/health` probe: engines serve it under the API
/// prefix and/or at the server root; probe every location until one answers.
///
/// The loopback engine-port fallback is appended only when no `base_url` is
/// configured: with a configured base URL, a stale local process on
/// `ports.engine` must never satisfy readiness for a different remote or
/// different-port engine.
pub(crate) fn health_candidates(config: &Config) -> Vec<String> {
    let base = config
        .base_url
        .as_deref()
        .map(|b| b.trim_end_matches('/'))
        .filter(|b| !b.is_empty());
    let mut out = Vec::new();
    if let Some(base) = base {
        out.push(format!("{base}/health"));
        if let Some(root) = server_root(base) {
            if !out.iter().any(|u| u == &format!("{root}/v1/health")) {
                out.push(format!("{root}/v1/health"));
            }
            if !out.iter().any(|u| u == &format!("{root}/health")) {
                out.push(format!("{root}/health"));
            }
        }
    } else if config.ports.engine != 0 {
        // No configured base URL: the engine port is the only address, so a
        // dead-port readiness check stays a single fast probe.
        out.push(format!(
            "http://127.0.0.1:{}/v1/health",
            config.ports.engine
        ));
    }
    out
}

/// The `/v1/models` probe URL for a config: the configured base URL when
/// present, else the loopback engine port. `None` when neither is set —
/// callers must treat that as "no endpoint to probe" instead of guessing a
/// different engine's address.
pub(crate) fn models_url(config: &Config) -> Option<String> {
    if let Some(base) = config
        .base_url
        .as_deref()
        .map(|b| b.trim_end_matches('/'))
        .filter(|b| !b.is_empty())
    {
        return Some(format!("{base}/models"));
    }
    if config.ports.engine != 0 {
        return Some(format!(
            "http://127.0.0.1:{}/v1/models",
            config.ports.engine
        ));
    }
    None
}

/// Candidate URLs for the `/version` probe.
fn version_candidates(config: &Config) -> Vec<String> {
    let base = match config
        .base_url
        .as_deref()
        .map(|b| b.trim_end_matches('/'))
        .filter(|b| !b.is_empty())
    {
        Some(b) => b.to_string(),
        None => return Vec::new(),
    };
    let mut out = Vec::new();
    if let Some(root) = server_root(&base) {
        out.push(format!("{root}/version"));
    }
    out.push(format!("{base}/version"));
    out
}

/// The dynamically detected profile of a running serving engine.
///
/// Produced by [`EngineProfile::discover`]: every field is wire-observed
/// evidence - the bound model id from `/v1/models`, the engine-reported
/// context window (`max_model_len` or llama.cpp's `meta.n_ctx`), the
/// `/version` string when published, and KV-cache facts parsed from
/// `/metrics` when present. The model id binds to the engine's single served
/// model when the config requests `None`/`"auto"`. A configured
/// `max_context` is capped by the engine-reported window so the budget gates
/// never exceed the context the engine can actually serve.
#[derive(Clone, Debug, PartialEq)]
pub struct EngineProfile {
    /// The canonical model id bound to the running engine.
    pub model_id: String,
    /// Effective context window: the configured `max_context` capped by the
    /// engine-reported window, or whichever one is available.
    pub max_context: Option<u32>,
    /// Engine-reported version string (`/version`), when present.
    pub engine_version: Option<String>,
    /// Whether Castor manages the engine process: strictly whether a
    /// `launch_command` is configured — never an engine product name.
    pub is_managed: bool,
}

impl EngineProfile {
    /// Fingerprint a running engine by probing `/v1/models`, `/health`,
    /// and `/version`.
    ///
    /// The probe is universal: any OpenAI-compatible serving engine works
    /// identically. The model id binds from `/v1/models`; `max_model_len`
    /// is adopted when reported; `/version` is an opportunistic telemetry
    /// source that never gates discovery.
    ///
    /// Model binding: when `config.model` is `None` or `"auto"`, the profile
    /// binds to the single model reported by `/v1/models` (erroring when the
    /// engine serves zero or multiple distinct models). An explicitly
    /// configured model is bound as-is and validated against the engine in
    /// [`super::lifecycle::EngineLifecycle::canary`].
    pub async fn discover(config: &Config, client: &reqwest::Client) -> Result<Self, String> {
        let mut models_json = None;
        for url in models_candidates(config) {
            if let Ok(json) = fetch_json(client, config, &url).await {
                models_json = Some(json);
                break;
            }
        }

        let mut version = None;
        for url in version_candidates(config) {
            if let Ok(json) = fetch_json(client, config, &url).await {
                version = json
                    .get("version")
                    .and_then(Value::as_str)
                    .map(String::from);
                break;
            }
        }

        let models_list = models_json
            .as_ref()
            .and_then(|v| v.get("data").and_then(Value::as_array))
            .map(|entries| {
                entries
                    .iter()
                    .filter_map(|e| e.get("id").and_then(Value::as_str).map(String::from))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();

        let model_id = match config.model.as_deref() {
            None | Some("auto") => match models_list.as_slice() {
                [single] => single.clone(),
                [] => return Err("cannot auto-bind a model: /v1/models reported no models".into()),
                many => {
                    let shown = many.join(", ");
                    return Err(format!(
                        "cannot auto-bind a model: engine serves multiple models [{shown}]; \
                         pin CASTOR_MODEL to one of them"
                    ));
                }
            },
            Some(explicit) => explicit.to_string(),
        };

        let mut reported_context: Option<u32> = None;
        if models_list.iter().any(|m| m == &model_id) {
            for entry in models_json
                .as_ref()
                .and_then(|v| v.get("data").and_then(Value::as_array))
                .into_iter()
                .flatten()
            {
                if entry.get("id").and_then(Value::as_str) == Some(model_id.as_str())
                    && let Some(len) = entry_context_window(entry)
                {
                    reported_context = Some(len);
                    break;
                }
            }
        } else if let Some(len) = context_window_from_any_entry(models_json.as_ref()) {
            // The engine reports a single context window without a
            // per-model value; adopt it.
            reported_context = Some(len);
        }

        Ok(Self {
            model_id,
            max_context: effective_context_window(config.max_context, reported_context),
            engine_version: version,
            is_managed: config.effective_launch_command().is_some(),
        })
    }
}

/// Engine-reported context window on one `/v1/models` entry: OpenAI-compatible
/// `max_model_len`, or llama.cpp's `meta.n_ctx` / top-level `n_ctx`.
pub(crate) fn entry_context_window(entry: &Value) -> Option<u32> {
    fn as_u32(value: Option<&Value>) -> Option<u32> {
        value
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
    }
    as_u32(entry.get("max_model_len"))
        .or_else(|| as_u32(entry.get("meta").and_then(|m| m.get("n_ctx"))))
        .or_else(|| as_u32(entry.get("n_ctx")))
}

/// Cap a configured context budget by the engine-reported window. Either side
/// may be absent; the configured value survives only when the engine reports
/// nothing or reports at least as much.
pub(crate) fn effective_context_window(
    configured: Option<u32>,
    reported: Option<u32>,
) -> Option<u32> {
    match (configured, reported) {
        (Some(pinned), Some(observed)) => Some(pinned.min(observed)),
        (pinned, observed) => pinned.or(observed),
    }
}

/// Extract the context window from the first `/v1/models` entry reporting one.
fn context_window_from_any_entry(models_json: Option<&Value>) -> Option<u32> {
    models_json?
        .get("data")
        .and_then(Value::as_array)?
        .iter()
        .find_map(entry_context_window)
}

/// GET `url`, expect a successful response, and parse the JSON body.
async fn fetch_json(client: &reqwest::Client, config: &Config, url: &str) -> Result<Value, String> {
    let mut request = client.get(url);
    if let Some(key) = &config.api_key {
        request = request.bearer_auth(key);
    }
    let response = request
        .send()
        .await
        .map_err(|e| format!("connection to {url} failed: {e}"))?;
    let status = response.status();
    if !status.is_success() {
        return Err(format!("upstream HTTP {status} from {url}"));
    }
    response
        .json()
        .await
        .map_err(|e| format!("malformed JSON from {url}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Json, Router, routing::get};
    use serde_json::json;

    fn test_config(base_url: Option<String>, model: Option<String>) -> Config {
        let mut config = super::super::test_config();
        config.base_url = base_url;
        config.model = model;
        config
    }

    async fn serve(app: Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://127.0.0.1:{}", addr.port())
    }

    fn models_json() -> Value {
        json!({
            "object": "list",
            "data": [{
                "id": "qwen3.8-27b",
                "object": "model",
                "owned_by": "vllm",
                "max_model_len": 150000,
            }]
        })
    }

    #[tokio::test]
    async fn discover_binds_model_and_adopts_max_model_len_from_models_list() {
        let base = serve(
            Router::new()
                .route("/v1/models", get(|| async { Json(models_json()) }))
                .route(
                    "/version",
                    get(|| async { Json(json!({"version": "0.31.0"})) }),
                ),
        )
        .await;
        let cfg = test_config(Some(format!("{base}/v1")), Some("auto".into()));
        let profile = EngineProfile::discover(&cfg, &reqwest::Client::new())
            .await
            .unwrap();
        assert_eq!(profile.model_id, "qwen3.8-27b");
        assert_eq!(profile.max_context, Some(150000));
        assert_eq!(profile.engine_version.as_deref(), Some("0.31.0"));
        assert!(!profile.is_managed, "no launch_command configured");
    }

    #[tokio::test]
    async fn discover_reports_is_managed_when_launch_command_configured() {
        let base =
            serve(Router::new().route("/v1/models", get(|| async { Json(models_json()) }))).await;
        let mut cfg = test_config(Some(format!("{base}/v1")), Some("qwen3.8-27b".into()));
        cfg.launch_command = Some("echo managed".into());
        let profile = EngineProfile::discover(&cfg, &reqwest::Client::new())
            .await
            .unwrap();
        assert!(profile.is_managed);
    }

    #[tokio::test]
    async fn discover_keeps_explicit_model_and_pinned_context() {
        let base =
            serve(Router::new().route("/v1/models", get(|| async { Json(models_json()) }))).await;
        let mut cfg = test_config(Some(format!("{base}/v1")), Some("qwen3.8-27b".into()));
        cfg.max_context = Some(32768);
        let profile = EngineProfile::discover(&cfg, &reqwest::Client::new())
            .await
            .unwrap();
        assert_eq!(profile.model_id, "qwen3.8-27b");
        assert_eq!(profile.max_context, Some(32768));
    }

    #[tokio::test]
    async fn discover_clamps_pinned_context_to_engine_reported() {
        let base =
            serve(Router::new().route("/v1/models", get(|| async { Json(models_json()) }))).await;
        let mut cfg = test_config(Some(format!("{base}/v1")), Some("qwen3.8-27b".into()));
        cfg.max_context = Some(1_000_000);
        let profile = EngineProfile::discover(&cfg, &reqwest::Client::new())
            .await
            .unwrap();
        assert_eq!(profile.max_context, Some(150000));
    }

    #[tokio::test]
    async fn discover_adopts_llamacpp_meta_n_ctx_context_window() {
        let base = serve(Router::new().route(
            "/v1/models",
            get(|| async {
                Json(json!({"data": [{
                    "id": "m1",
                    "owned_by": "llamacpp",
                    "meta": {"n_ctx": 524288, "n_ctx_train": 1048576}
                }]}))
            }),
        ))
        .await;
        let mut cfg = test_config(Some(format!("{base}/v1")), Some("m1".into()));
        cfg.max_context = Some(1_048_576);
        let profile = EngineProfile::discover(&cfg, &reqwest::Client::new())
            .await
            .unwrap();
        assert_eq!(profile.max_context, Some(524288));
    }

    #[tokio::test]
    async fn discover_binds_plain_models_list_without_version_or_metrics() {
        let base = serve(Router::new().route(
            "/v1/models",
            get(|| async { Json(json!({"data": [{"id": "m1", "owned_by": "acme"}]})) }),
        ))
        .await;
        let cfg = test_config(Some(format!("{base}/v1")), Some("m1".into()));
        let profile = EngineProfile::discover(&cfg, &reqwest::Client::new())
            .await
            .unwrap();
        assert_eq!(profile.model_id, "m1");
        assert_eq!(profile.max_context, None);
        assert_eq!(profile.engine_version, None);
    }

    #[tokio::test]
    async fn discover_auto_bind_fails_on_multiple_models() {
        let base = serve(Router::new().route(
            "/v1/models",
            get(|| async {
                Json(json!({"data": [
                    {"id": "a", "owned_by": "vllm"},
                    {"id": "b", "owned_by": "vllm"}
                ]}))
            }),
        ))
        .await;
        let cfg = test_config(Some(format!("{base}/v1")), None);
        let err = EngineProfile::discover(&cfg, &reqwest::Client::new())
            .await
            .unwrap_err();
        assert!(err.contains("multiple models"), "{err}");
    }

    /// Only a TRAILING `/v1` path segment is stripped: interior `/v1`
    /// substrings (`/v1.5`, `/v1chat`) must survive intact.
    #[test]
    fn server_root_strips_only_trailing_v1_segment() {
        // Plain trailing /v1: stripped.
        assert_eq!(
            server_root("http://h:1234/v1").as_deref(),
            Some("http://h:1234")
        );
        // Nested prefix with trailing /v1: stripped.
        assert_eq!(
            server_root("http://h:1234/openai/v1").as_deref(),
            Some("http://h:1234/openai")
        );
        // No /v1 at all: scheme + host + port only.
        assert_eq!(
            server_root("http://h:1234/api").as_deref(),
            Some("http://h:1234")
        );
        // Interior `/v1.5`: NOT a trailing segment — the URL falls back to
        // scheme + host + port (the path is dropped by the Url fallback, but
        // crucially `/v1.5` is never mistaken for the API prefix).
        assert_eq!(
            server_root("http://h:1234/v1.5/chat").as_deref(),
            Some("http://h:1234")
        );
        // `/v1chat`: interior substring, never stripped as a segment.
        assert_eq!(
            server_root("http://h:1234/v1chat").as_deref(),
            Some("http://h:1234")
        );
        // Trailing slash after /v1 still strips.
        assert_eq!(
            server_root("http://h:1234/v1/").as_deref(),
            Some("http://h:1234")
        );
    }

    /// A configured `base_url` never gains a loopback `ports.engine`
    /// fallback candidate: a stale local process on that port must never
    /// satisfy readiness or the canary for a different engine. The fallback
    /// exists only when no base URL is configured.
    #[test]
    fn health_candidates_never_mix_loopback_port_into_configured_base_url() {
        let mut cfg = test_config(Some("http://remote.example:9999/v1".into()), None);
        cfg.ports.engine = 18020;
        let candidates = health_candidates(&cfg);
        assert!(
            !candidates.iter().any(|u| u.contains("127.0.0.1")),
            "configured base_url must not gain a loopback candidate: {candidates:?}"
        );
        assert_eq!(
            candidates,
            vec![
                "http://remote.example:9999/v1/health".to_string(),
                "http://remote.example:9999/health".to_string(),
            ]
        );

        // No base URL: the engine port is the only candidate.
        let mut cfg = test_config(None, None);
        cfg.ports.engine = 18020;
        assert_eq!(
            health_candidates(&cfg),
            vec!["http://127.0.0.1:18020/v1/health".to_string()]
        );
    }

    /// The single-source models-URL resolution: configured base URL first,
    /// loopback engine port as fallback, `None` when neither resolves.
    #[test]
    fn models_url_resolution_is_single_sourced() {
        let mut cfg = test_config(Some("http://remote.example:9999/v1/".into()), None);
        cfg.ports.engine = 18020;
        assert_eq!(
            models_url(&cfg).as_deref(),
            Some("http://remote.example:9999/v1/models")
        );

        let mut cfg = test_config(None, None);
        cfg.ports.engine = 18020;
        assert_eq!(
            models_url(&cfg).as_deref(),
            Some("http://127.0.0.1:18020/v1/models")
        );

        let mut cfg = test_config(None, None);
        cfg.ports.engine = 0;
        assert_eq!(models_url(&cfg), None);
    }
}
