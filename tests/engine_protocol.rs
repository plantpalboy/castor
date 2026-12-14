//! Backend-agnostic integration gate: OpenAI wire protocol, streaming,
//! reasoning, tool calls, the DGI probe, readiness, and engine lifecycle.
//!
//! Everything here runs against ephemeral loopback HTTP fixtures (or, for the
//! lifecycle tests, harmless local child processes). No test touches a real
//! serving engine; the live round-trip tests are `#[ignore]`-gated behind
//! `ALLOW_ENGINE_INTERRUPT=1` and explicit endpoints.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::{
    Json, Router,
    routing::{get, post},
};
use castor::config::{Config, load_with};
use castor::engine::{EngineClient, EngineLifecycle, Message, ToolSchema};
use castor::state::StateDir;
use serde_json::{Value, json};

/// A single chat request to a mock engine never legitimately takes minutes.
const PROBE_TIMEOUT: Duration = Duration::from_secs(30);

static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Fixture {
    root: PathBuf,
    config: Config,
    /// Held until [`Self::release_port`]: the port marker names a port this
    /// process owns, so the launched engine's bind can never race another
    /// test's `available_port()` pick and fail on `AddrInUse`.
    _port_claim: Option<std::net::TcpListener>,
}

impl Fixture {
    fn new(base: &str) -> Self {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join(".scratch/engine-tests")
            .join(format!(
                "{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::SeqCst)
            ));
        std::fs::create_dir_all(&root).unwrap();
        let root = root.canonicalize().unwrap();
        let config = load_with(|key| match key {
            "CASTOR_STATE_DIR" => Some(root.to_string_lossy().into()),
            "CASTOR_BASE_URL" => Some(base.into()),
            "CASTOR_MODEL" => Some("fixture".into()),
            _ => None,
        })
        .unwrap()
        .config;
        Self {
            root,
            config,
            _port_claim: Some(std::net::TcpListener::bind("127.0.0.1:0").unwrap()),
        }
    }

    fn cli(&self, action: &str) -> std::process::Command {
        let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_castor"));
        // Pin every relevant field so a developer's live-engine settings cannot
        // leak in. The env pair filter drops empty values, so pin the optional
        // lifecycle commands to empty strings to guarantee they stay unset.
        command
            .args(["server", action])
            .env("CASTOR_STATE_DIR", &self.root)
            .env("CASTOR_BASE_URL", self.config.base_url.as_ref().unwrap())
            .env("CASTOR_MODEL", "fixture")
            .env(
                "CASTOR_LAUNCH_COMMAND",
                self.config.launch_command.as_deref().unwrap_or(""),
            )
            .env(
                "CASTOR_STOP_COMMAND",
                self.config.stop_command.as_deref().unwrap_or(""),
            )
            .env(
                "CASTOR_API_KEY",
                self.config.api_key.as_deref().unwrap_or(""),
            )
            .env(
                "CASTOR_BOOT_TIMEOUT_SECS",
                self.config.boot_timeout_secs.to_string(),
            )
            .env("ALLOW_ENGINE_INTERRUPT", "0");
        command
    }

    fn manage(&mut self) {
        let exe = std::env::current_exe().unwrap();
        self.config.launch_command = Some(format!(
            "\"{}\" --exact fixture_server --nocapture",
            exe.display()
        ));
        // The fixture binds within milliseconds; a short ceiling keeps a
        // broken boot from stalling the suite while leaving the happy path
        // unaffected.
        self.config.boot_timeout_secs = 5;
        let port = self.port();
        // The CLI's readiness probes target the fixture's own port, not the
        // placeholder base URL: point the config at it before the port file
        // is written so the launched engine and the probes agree.
        self.config.base_url = Some(format!("http://127.0.0.1:{port}/v1"));
        std::fs::write(self.root.join("fixture-port"), port.to_string()).unwrap();
    }

    /// The port this fixture's engine will bind: the one claimed at
    /// construction. [`Self::release_port`] hands it over to the launched
    /// engine at `start` time; until then this process owns it, so no other
    /// test's fixture can win the same port in between.
    fn port(&self) -> u16 {
        self._port_claim
            .as_ref()
            .unwrap()
            .local_addr()
            .unwrap()
            .port()
    }

    /// Release the claimed port so the launched fixture engine can bind it.
    fn release_port(&mut self) {
        self._port_claim = None;
    }

    /// Like [`Self::cli`] but with a short boot timeout so a boot-timeout
    /// scenario completes in seconds instead of the full configured window.
    fn cli_timeout(&self, action: &str, secs: u64) -> std::process::Command {
        let mut command = self.cli(action);
        command.env("CASTOR_BOOT_TIMEOUT_SECS", secs.to_string());
        command
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        // Clean up any leftover managed fixture: if a `castor server start`
        // left an `engine.pid` (e.g. the test failed before its `stop`),
        // terminate that process tree here so no orphaned engine server
        // survives the suite. The state dir itself is kept for inspection
        // (scratch is never committed).
        let pid_path = self.root.join("engine.pid");
        let Ok(raw) = std::fs::read_to_string(&pid_path) else {
            return;
        };
        let Ok(value) = serde_json::from_str::<serde_json::Value>(raw.trim()) else {
            return;
        };
        let Some(pid) = value.get("pid").and_then(|p| p.as_u64()) else {
            return;
        };
        if cfg!(windows) {
            // A non-zero exit means the tree outlived the fixture: surface
            // it so a leaked engine server is never silent.
            let killed = std::process::Command::new("taskkill")
                .args(["/F", "/T", "/PID", &pid.to_string()])
                .status();
            assert!(
                matches!(&killed, Ok(status) if status.success()),
                "leftover fixture engine pid {pid} could not be terminated: {killed:?}"
            );
        } else {
            #[cfg(unix)]
            unsafe {
                libc::kill(pid as i32, libc::SIGKILL);
            }
        }
        let _ = std::fs::remove_file(pid_path);
    }
}

fn text(output: &std::process::Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

async fn mock(app: Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{address}/v1")
}

fn readiness_routes() -> Router {
    Router::new()
        .route("/v1/health", get(|| async { Json(json!({"status":"ok"})) }))
        .route(
            "/v1/models",
            get(|| async { Json(json!({"data":[{"id":"fixture"}]})) }),
        )
}

/// The fixture "engine" launched by `castor server start` in the separate
/// -process lifecycle tests. Runs only when `CASTOR_STATE_DIR` and a
/// `fixture-port` marker are present; otherwise exits immediately so a stray
/// execution of the test binary never binds a port.
#[tokio::test]
async fn fixture_server() {
    let Ok(root) = std::env::var("CASTOR_STATE_DIR") else {
        return;
    };
    let port_path = PathBuf::from(root.clone()).join("fixture-port");
    if !port_path.exists() {
        return;
    }
    let port: u16 = std::fs::read_to_string(port_path)
        .ok()
        .and_then(|raw| raw.trim().parse().ok())
        .unwrap_or(0);
    // A missing or unparseable port marker means this execution was not
    // launched as a managed fixture: exit rather than block a caller that is
    // waiting for a readiness probe.
    if port == 0 {
        let _ = std::fs::write(
            PathBuf::from(&root).join("fixture-no-port.txt"),
            format!("pid={} no parsable fixture-port", std::process::id()),
        );
        std::process::exit(8);
    }
    let env_dump: Vec<String> = std::env::vars()
        .filter(|(k, _)| k.starts_with("CASTOR"))
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    let _ = std::fs::write(
        PathBuf::from(&root).join("fixture-env.txt"),
        format!("pid={} env={:?}", std::process::id(), env_dump),
    );
    if std::env::var("CASTOR_ENGINE_FIXTURE_FAIL").as_deref() == Ok("1") {
        eprintln!("fixture launch failure");
        let _ = std::fs::write(
            PathBuf::from(&root).join("fixture-ran.txt"),
            format!("fail pid={}", std::process::id()),
        );
        std::process::exit(7);
    }
    if std::env::var("CASTOR_ENGINE_FIXTURE_LOAD").as_deref() == Ok("1") {
        let listener =
            match tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, port)).await {
                Ok(l) => l,
                Err(e) => {
                    let _ = std::fs::write(
                        PathBuf::from(&root).join("fixture-bind.txt"),
                        format!("bind error: {e}"),
                    );
                    std::process::exit(9);
                }
            };
        let _ = std::fs::write(
            PathBuf::from(&root).join("fixture-bind.txt"),
            format!("bound pid={}", std::process::id()),
        );
        let app = Router::new().route(
            "/v1/health",
            get(|| async {
                (
                    axum::http::StatusCode::SERVICE_UNAVAILABLE,
                    "fixture loading model",
                )
            }),
        );
        axum::serve(listener, app).await.unwrap();
        return;
    }
    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, port))
        .await
        .unwrap();
    axum::serve(listener, readiness_routes()).await.unwrap();
}

/// Run a child CLI invocation to completion within a hard deadline so a
/// regression can never hang the suite.
fn bounded_output(command: &mut std::process::Command) -> std::process::Output {
    let mut child = command
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            if let Some(mut pipe) = child.stdout.take() {
                use std::io::Read as _;
                let _ = pipe.read_to_end(&mut stdout);
            }
            if let Some(mut pipe) = child.stderr.take() {
                use std::io::Read as _;
                let _ = pipe.read_to_end(&mut stderr);
            }
            return std::process::Output {
                status,
                stdout,
                stderr,
            };
        }
        assert!(
            std::time::Instant::now() < deadline,
            "castor CLI invocation exceeded its deadline"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Like [`bounded_output`] but for an already-spawned child: drains its pipes
/// under the same hard deadline.
fn bounded_wait(mut child: std::process::Child) -> std::process::Output {
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            if let Some(mut pipe) = child.stdout.take() {
                use std::io::Read as _;
                let _ = pipe.read_to_end(&mut stdout);
            }
            if let Some(mut pipe) = child.stderr.take() {
                use std::io::Read as _;
                let _ = pipe.read_to_end(&mut stderr);
            }
            return std::process::Output {
                status,
                stdout,
                stderr,
            };
        }
        assert!(
            std::time::Instant::now() < deadline,
            "castor CLI invocation exceeded its deadline"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn managed_start_status_stop_across_invocations() {
    let mut fixture = Fixture::new("http://127.0.0.1:1/v1");
    fixture.manage();
    let port = fixture.port();
    fixture.release_port();
    let started = bounded_output(&mut fixture.cli("start"));
    assert!(started.status.success(), "{}", text(&started));
    let healthy = bounded_output(&mut fixture.cli("status"));
    assert!(healthy.status.success(), "{}", text(&healthy));
    let again = bounded_output(&mut fixture.cli("start"));
    assert!(again.status.success(), "{}", text(&again));
    assert!(text(&again).contains("already running"));
    let stopped = bounded_output(&mut fixture.cli("stop"));
    assert!(stopped.status.success(), "{}", text(&stopped));
    // The managed child's listener is gone: the whole process tree was killed.
    assert!(std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).is_err());
    // Shutdown acknowledgement must precede the next launch without a record race.
    assert!(bounded_output(&mut fixture.cli("start")).status.success());
    assert!(bounded_output(&mut fixture.cli("stop")).status.success());
}

#[test]
fn launch_exit_and_timeout_preserve_errors_and_cleanup() {
    for (flag, expected) in [
        ("CASTOR_ENGINE_FIXTURE_FAIL", "fixture launch failure"),
        ("CASTOR_ENGINE_FIXTURE_LOAD", "fixture loading model"),
    ] {
        let mut fixture = Fixture::new("http://127.0.0.1:1/v1");
        fixture.manage();
        let port = fixture.port();
        fixture.release_port();
        let failed = bounded_output(fixture.cli_timeout("start", 1).env(flag, "1"));
        assert!(!failed.status.success(), "{}", text(&failed));
        assert!(text(&failed).contains(expected), "{}", text(&failed));
        assert!(std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).is_err());
    }
}

#[test]
fn concurrent_start_does_not_create_two_owners() {
    let mut fixture = Fixture::new("http://127.0.0.1:1/v1");
    fixture.manage();
    fixture.release_port();
    let first = fixture.cli("start").spawn().unwrap();
    // Every CLI invocation is bounded: no unbounded `.output()`/`wait` that a
    // regression could hang the suite on.
    let second = bounded_output(&mut fixture.cli("start"));
    let first = bounded_wait(first);
    assert!(
        first.status.success() || second.status.success(),
        "{} {}",
        text(&first),
        text(&second)
    );
    let unhealthy = if first.status.success() {
        &second
    } else {
        &first
    };
    // The loser never fails outright: it either succeeds (engine healthy) or
    // converges by waiting out the concurrent boot (boot timeout, bounded by
    // CASTOR_BOOT_TIMEOUT_SECS) — a hard "boot lock held" rejection is no
    // longer a valid outcome for `server start`.
    if !unhealthy.status.success() {
        let output = text(unhealthy);
        assert!(
            output.contains("timed out waiting for concurrent engine boot"),
            "{}",
            output
        );
    }
    assert!(bounded_output(&mut fixture.cli("status")).status.success());
    assert!(bounded_output(&mut fixture.cli("stop")).status.success());
}

#[test]
fn unowned_stop_is_refused() {
    let fixture = Fixture::new("http://127.0.0.1:1/v1");
    let unowned = fixture.cli("stop").output().unwrap();
    assert!(!unowned.status.success());
    assert!(
        text(&unowned).contains("no stop_command"),
        "{}",
        text(&unowned)
    );
}

#[tokio::test]
async fn external_server_readiness_authentication_and_alias() {
    let base = mock(readiness_routes().route_layer(axum::middleware::from_fn(
        |request: axum::extract::Request, next: axum::middleware::Next| async move {
            assert_eq!(request.headers()["authorization"], "Bearer fixture-key");
            next.run(request).await
        },
    )))
    .await;
    let mut fixture = Fixture::new(&base);
    fixture.config.api_key = Some("fixture-key".into());
    let lifecycle = EngineLifecycle::new(&fixture.config, &StateDir::new(&fixture.root));
    lifecycle.ensure_running().await.unwrap();
    // No `stop_command` and no recorded `engine.pid`: stopping an unowned
    // external server is refused cleanly — Castor kills only what it manages.
    assert!(lifecycle.stop().await.is_err());
    fixture.config.model = Some("wrong-alias".into());
    let error = EngineLifecycle::new(&fixture.config, &StateDir::new(&fixture.root))
        .readiness()
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("--alias"), "{error}");
}

#[tokio::test]
async fn health_loading_and_http_errors_are_visible() {
    let base = mock(Router::new().route(
        "/v1/health",
        get(|| async { (axum::http::StatusCode::SERVICE_UNAVAILABLE, "Loading model") }),
    ))
    .await;
    let fixture = Fixture::new(&base);
    let lifecycle = EngineLifecycle::new(&fixture.config, &StateDir::new(&fixture.root));
    let error = lifecycle.ensure_running().await.unwrap_err().to_string();
    assert!(
        error.contains("503") && error.contains("Loading model"),
        "{error}"
    );
}

#[tokio::test]
async fn prefix_and_json_configuration_are_preserved() {
    let base = mock(Router::new().nest("/prefix", readiness_routes()))
        .await
        .replace("/v1", "/prefix/v1/");
    let fixture = Fixture::new(&base);
    std::fs::write(
        fixture.root.join("config.json"),
        json!({"base_url":base, "model":"fixture"}).to_string(),
    )
    .unwrap();
    let loaded = load_with(|key| {
        if key == "CASTOR_STATE_DIR" {
            Some(fixture.root.to_string_lossy().into())
        } else {
            None
        }
    })
    .unwrap();
    assert_eq!(loaded.sources.base_url, castor::config::Source::File);
    EngineLifecycle::new(&loaded.config, &StateDir::new(&fixture.root))
        .readiness()
        .await
        .unwrap();
}

#[tokio::test]
async fn malformed_health_and_wrong_model_are_not_ready() {
    for body in ["not json", "{\"status\":\"loading\"}"] {
        let base = mock(Router::new().route("/v1/health", get(move || async move { body }))).await;
        let fixture = Fixture::new(&base);
        let error = EngineLifecycle::new(&fixture.config, &StateDir::new(&fixture.root))
            .readiness()
            .await
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("malformed") || error.contains("loading"),
            "{error}"
        );
    }
}

#[tokio::test]
async fn gate_http_failure_preserves_status_and_body() {
    let base = mock(Router::new().route(
        "/v1/chat/completions",
        post(|| async {
            (
                axum::http::StatusCode::UNAUTHORIZED,
                "fixture authentication required",
            )
        }),
    ))
    .await;
    let fixture = Fixture::new(&base);
    let error = tokio::time::timeout(
        PROBE_TIMEOUT,
        castor::mcp::dgi::evaluate_configured_model_probe(
            &fixture.config,
            fixture
                .config
                .model
                .as_deref()
                .expect("fixture pins a model"),
            "task",
            &reqwest::Client::new(),
        ),
    )
    .await
    .expect("DGI probe deadline exceeded")
    .unwrap_err();
    assert!(
        error.contains("401") && error.contains("fixture authentication required"),
        "{error}"
    );
}

#[tokio::test]
async fn constrained_gate_validates_verdicts_and_request() {
    for verdict in ["ADMIT", "OVERLOADED", "INVALID", "EXTRA"] {
        let base = mock(Router::new().route("/v1/chat/completions", post(move |headers: axum::http::HeaderMap, Json(body): Json<Value>| async move {
            assert_eq!(headers["authorization"], "Bearer fixture-key");
            assert_eq!(body["reasoning_effort"], "none");
            assert_eq!(body["max_tokens"], 1);
            assert_eq!(body["temperature"], 0);
            assert_eq!(body["logprobs"], true);
            assert_eq!(body["top_logprobs"], 20);
            assert_eq!(body["chat_template_kwargs"], json!({"enable_thinking": false}));
            assert!(body.get("response_format").is_none());
            let user_msg = body["messages"][1]["content"].as_str().unwrap();
            assert!(user_msg.starts_with("<dispatch>\ntask\n</dispatch>"));
            // "INVALID" simulates a non-terminal finish_reason (the gate
            // fail-closes); the rest decode from the token-0 verdict logit.
            let (finish, token, top) = match verdict {
                "INVALID" => ("tool_calls".to_string(), String::new(), json!([])),
                "OVERLOADED" => (
                    "length".to_string(),
                    "OVER".to_string(),
                    json!([{"token":"OVER","logprob":-0.2},{"token":"AD","logprob":-3.0}]),
                ),
                other => (
                    "length".to_string(),
                    if other == "EXTRA" { "AD".to_string() } else { other.to_string() },
                    json!([{"token":"AD","logprob":-0.00014},{"token":"OVER","logprob":-10.5}]),
                ),
            };
            Json(json!({"choices":[{"finish_reason":finish, "message":{"content":token},
                "logprobs":{"content":[{"token":token,"logprob":top[0]["logprob"],"top_logprobs":top}]}}]}))
        }))).await;
        let mut fixture = Fixture::new(&base);
        fixture.config.api_key = Some("fixture-key".into());
        let result = tokio::time::timeout(
            PROBE_TIMEOUT,
            castor::mcp::dgi::evaluate_configured_model_probe(
                &fixture.config,
                fixture
                    .config
                    .model
                    .as_deref()
                    .expect("fixture pins a model"),
                "task",
                &reqwest::Client::new(),
            ),
        )
        .await
        .expect("DGI probe deadline exceeded");
        match verdict {
            "ADMIT" => assert_eq!(result.unwrap(), castor::mcp::dgi::DgiVerdict::Admit),
            "OVERLOADED" => assert!(result.unwrap().is_reject()),
            // "EXTRA" (a token-0 ADMIT logit) must decode as Admit.
            "EXTRA" => assert_eq!(result.unwrap(), castor::mcp::dgi::DgiVerdict::Admit),
            _ => assert!(result.is_err()),
        }
    }
}

#[tokio::test]
async fn chat_reasoning_and_tool_history() {
    let base = mock(Router::new().route("/v1/chat/completions", post(|Json(body): Json<Value>| async move {
        assert!(body.get("chat_template_kwargs").is_none());
        assert_eq!(body["tools"][0]["function"]["name"], "inspect");
        assert_eq!(body["messages"][1]["tool_call_id"], "call-one");
        assert_eq!(body["messages"][0]["tool_calls"][0]["id"], "call-one");
        Json(json!({"choices":[{"finish_reason":"stop","message":{"content":body.to_string()}}]}))
    }))).await;
    let fixture = Fixture::new(&base);
    let client = EngineClient::from_config(&fixture.config).unwrap();
    let messages = vec![
        Message {
            role: "assistant".into(),
            tool_calls: vec![castor::engine::ToolCall {
                id: "call-one".into(),
                name: "inspect".into(),
                arguments: "{}".into(),
                ..Default::default()
            }],
            ..Default::default()
        },
        Message {
            role: "tool".into(),
            content: "found".into(),
            tool_call_id: Some("call-one".into()),
            ..Default::default()
        },
    ];
    let tools = vec![ToolSchema {
        name: "inspect".into(),
        description: "inspect".into(),
        parameters: json!({"type":"object"}),
    }];
    for effort in [Some("low"), Some("medium"), Some("xhigh"), None] {
        let completion =
            tokio::time::timeout(PROBE_TIMEOUT, client.chat(&messages, &tools, false, effort))
                .await
                .expect("chat deadline exceeded")
                .unwrap();
        let body: Value = serde_json::from_str(&completion.content).unwrap();
        assert_eq!(body.get("reasoning_effort").and_then(Value::as_str), effort);
    }
}

#[tokio::test]
async fn fragmented_stream_has_multiple_tools_utf8_and_usage() {
    use axum::body::{Body, Bytes};
    use axum::response::IntoResponse;
    let base = mock(Router::new().route("/v1/chat/completions", post(|Json(body): Json<Value>| async move {
        assert_eq!(body["stream_options"]["include_usage"], true);
        let frames = [
            json!({"choices":[{"delta":{"content":"héllo", "tool_calls":[{"index":0,"id":"one","function":{"name":"inspect", "arguments":"{\"x\":"}}, {"index":1,"id":"two","function":{"name":"inspect", "arguments":"{}"}}]}}]}),
            json!({"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]},"finish_reason":"tool_calls"}]}),
            json!({"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":3}}}),
        ];
        let mut data = frames.iter().map(|f| format!("data: {f}\n\n")).collect::<String>();
        data.push_str("data: [DONE]\n\n");
        let chunks = data.into_bytes().into_iter().map(|b| Ok::<_, std::convert::Infallible>(Bytes::from(vec![b]))).collect::<Vec<_>>();
        ([("content-type", "text/event-stream")], Body::from_stream(futures_util::stream::iter(chunks))).into_response()
    }))).await;
    let fixture = Fixture::new(&base);
    let completion = tokio::time::timeout(
        PROBE_TIMEOUT,
        EngineClient::from_config(&fixture.config).unwrap().chat(
            &[Message {
                role: "user".into(),
                content: "hi".into(),
                ..Default::default()
            }],
            &[],
            true,
            None,
        ),
    )
    .await
    .expect("stream deadline exceeded")
    .unwrap();
    assert_eq!(completion.content, "héllo");
    assert_eq!(completion.tool_calls.len(), 2);
    assert_eq!(completion.tool_calls[0].arguments, "{\"x\":1}");
    assert_eq!(completion.tool_calls[1].id, "two");
    assert_eq!(completion.metrics.prompt_tokens, Some(10));
    assert_eq!(completion.metrics.cached_tokens, Some(3));
    assert_eq!(completion.metrics.completion_tokens, Some(5));
}

#[tokio::test]
async fn streaming_errors_and_disconnects_are_not_completions() {
    for data in [
        "data: {\"error\":{\"message\":\"fixture slot failed\"}}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n",
    ] {
        let base = mock(Router::new().route(
            "/v1/chat/completions",
            post(move || async move { ([("content-type", "text/event-stream")], data) }),
        ))
        .await;
        let fixture = Fixture::new(&base);
        let error = tokio::time::timeout(
            PROBE_TIMEOUT,
            EngineClient::from_config(&fixture.config)
                .unwrap()
                .chat(&[], &[], true, None),
        )
        .await
        .expect("stream deadline exceeded")
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("fixture slot failed") || error.contains("finish_reason"),
            "{error}"
        );
    }
}

/// Attach to an already running server; this test never starts or stops it.
#[tokio::test]
#[ignore = "requires CASTOR_EXISTING_BASE_URL, CASTOR_EXISTING_MODEL and ALLOW_ENGINE_INTERRUPT=1"]
async fn live_existing_engine_tool_round_trip() {
    assert_eq!(std::env::var("ALLOW_ENGINE_INTERRUPT").as_deref(), Ok("1"));
    let base = std::env::var("CASTOR_EXISTING_BASE_URL").expect("set CASTOR_EXISTING_BASE_URL");
    let model = std::env::var("CASTOR_EXISTING_MODEL").expect("set CASTOR_EXISTING_MODEL");
    let mut fixture = Fixture::new(&base);
    fixture.config.model = Some(model);
    fixture.config.api_key = std::env::var("CASTOR_API_KEY").ok();
    EngineLifecycle::new(&fixture.config, &StateDir::new(&fixture.root))
        .readiness()
        .await
        .unwrap();
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(120))
        .build()
        .unwrap();
    let verdict = castor::mcp::dgi::evaluate_configured_model_probe(
        &fixture.config,
        fixture
            .config
            .model
            .as_deref()
            .expect("fixture pins a model"),
        "Use the get_number tool to retrieve a number and report it.",
        &http,
    )
    .await
    .unwrap();
    assert_eq!(verdict, castor::mcp::dgi::DgiVerdict::Admit);
    assert_tool_round_trip(&fixture.config).await;
}

async fn assert_tool_round_trip(config: &Config) {
    let client = EngineClient::from_config(config).unwrap();
    let mut messages = vec![Message {
        role: "user".into(),
        content: "Call the get_number tool, then tell me the returned number.".into(),
        ..Default::default()
    }];
    let tools = vec![ToolSchema {
        name: "get_number".into(),
        description: "Return a number. Call this to obtain the requested number.".into(),
        parameters: json!({"type":"object", "properties":{}, "additionalProperties":false}),
    }];
    let first = tokio::time::timeout(
        Duration::from_secs(120),
        client.chat(&messages, &tools, true, None),
    )
    .await
    .unwrap()
    .unwrap();
    assert!(
        !first.tool_calls.is_empty(),
        "model did not call get_number: {}",
        first.content
    );
    messages.push(Message {
        role: "assistant".into(),
        content: first.content,
        tool_calls: first.tool_calls.clone(),
        ..Default::default()
    });
    for call in first.tool_calls {
        assert_eq!(call.name, "get_number");
        messages.push(Message {
            role: "tool".into(),
            content: "{\"number\":42}".into(),
            tool_call_id: Some(call.id),
            ..Default::default()
        });
    }
    let second = tokio::time::timeout(
        Duration::from_secs(120),
        client.chat(&messages, &[], true, None),
    )
    .await
    .unwrap()
    .unwrap();
    assert!(second.content.contains("42"), "{}", second.content);
}

/// Run explicitly against a user-installed serving engine via `launch_command`.
#[tokio::test]
#[ignore = "requires CASTOR_LAUNCH_COMMAND and ALLOW_ENGINE_INTERRUPT=1"]
async fn live_managed_engine_tool_round_trip() {
    assert_eq!(std::env::var("ALLOW_ENGINE_INTERRUPT").as_deref(), Ok("1"));
    let launch = std::env::var("CASTOR_LAUNCH_COMMAND").expect("set CASTOR_LAUNCH_COMMAND");
    let mut fixture = Fixture::new("http://127.0.0.1:1/v1");
    let port = fixture.port();
    fixture.release_port();
    fixture.config.base_url = Some(format!("http://127.0.0.1:{port}/v1"));
    fixture.config.launch_command = Some(launch);
    fixture.config.boot_timeout_secs = 180;
    let output = fixture.cli("start").output().unwrap();
    assert!(output.status.success(), "{}", text(&output));
    assert_tool_round_trip(&fixture.config).await;
    assert!(fixture.cli("stop").output().unwrap().status.success());
}

/// Adversarial verification: lifecycle management is determined strictly by
/// whether a `launch_command` is configured — never by an engine product name.
#[tokio::test]
async fn test_lifecycle_management_is_launch_command_only() {
    use axum::{Json, routing::get};
    use castor::engine::backend::EngineProfile;

    // Exercise the real production classifier: `EngineProfile::discover`
    // derives `is_managed` strictly from `Config::effective_launch_command`
    // against a live `/v1/models` endpoint — never from an engine product
    // name or any other field.
    let base = mock(Router::new().route(
        "/v1/models",
        get(|| async { Json(json!({"data":[{"id":"fixture"}]})) }),
    ))
    .await;
    let mut cfg = Fixture::new(&base).config.clone();
    cfg.launch_command = None;
    cfg.stop_command = None;
    let client = reqwest::Client::new();
    let unmanaged = EngineProfile::discover(&cfg, &client).await.unwrap();
    assert!(!unmanaged.is_managed, "no launch_command configured");

    cfg.launch_command = Some("echo managed".into());
    let managed = EngineProfile::discover(&cfg, &client).await.unwrap();
    assert!(managed.is_managed, "launch_command configured");
}

/// Adversarial verification that reasoning-only streams populate reasoning_content
/// and complete successfully without triggering DegenerateFinalError.
#[tokio::test]
async fn test_reasoning_only_stream_preserves_content() {
    use axum::body::{Body, Bytes};
    use axum::response::IntoResponse;

    let base = mock(Router::new().route(
        "/v1/chat/completions",
        post(|Json(_body): Json<Value>| async move {
            let frames = [
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Deep thinking tokens...\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\" and final conclusion.\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":20}}\n\n",
                "data: [DONE]\n\n",
            ];
            let stream = futures_util::stream::iter(
                frames.map(|f| Ok::<Bytes, std::convert::Infallible>(Bytes::from(f))),
            );
            (
                [("content-type", "text/event-stream")],
                Body::from_stream(stream),
            )
                .into_response()
        }),
    ))
    .await;

    let cfg = Fixture::new(&base).config.clone();
    let client = EngineClient::from_config(&cfg).unwrap();

    let completion = tokio::time::timeout(
        PROBE_TIMEOUT,
        client.chat(&[Message::default()], &[], true, None),
    )
    .await
    .expect("stream deadline exceeded")
    .unwrap();

    assert!(completion.content.is_empty());
    assert_eq!(
        completion.reasoning_content.as_deref(),
        Some("Deep thinking tokens... and final conclusion.")
    );
    assert_eq!(completion.finish_reason.as_deref(), Some("stop"));
}
