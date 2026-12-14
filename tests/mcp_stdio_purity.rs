//! Stdio-purity gate: the `castor` binary must speak nothing but JSON-RPC on
//! stdout. Every test here spawns the real binary via
//! `env!("CARGO_BIN_EXE_castor")` so Cargo builds the fresh binary before the
//! test runs — a lib test resolving the binary through `current_exe()` would
//! instead risk exercising a stale `target/debug` artifact.

use serde_json::{json, Value};
use std::process::Stdio;

const INITIALIZE: &str = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test","version":"0.0.0"}}}"#;
const INITIALIZED: &str = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;

/// A workspace-root dispatch cwd for stdio dispatch tests. The dispatch
/// contract requires an existing directory (`validate_cwd_dir`), and the
/// literal `/tmp` is not a directory on Windows (MSYS path mangling and
/// `C:\tmp` confusion made it flaky there), so dispatch tests target the
/// real repo root.
fn test_dispatch_cwd() -> String {
    std::env::current_dir()
        .expect("current dir")
        .to_string_lossy()
        .into_owned()
}

/// Spawn the binary with an isolated state dir and piped stdio. `extra_env`
/// layers additional environment on top of the cleared baseline.
fn spawn(extra_env: &[(&str, &str)]) -> (
    castor::platform::TempDirGuard,
    tokio::process::Child,
    tokio::io::BufReader<tokio::process::ChildStdout>,
    tokio::process::ChildStdin,
) {
    let state_guard = castor::platform::TempDirGuard::new("castor-mcp-test");
    let state_dir = state_guard.path().to_path_buf();
    let mut cmd = tokio::process::Command::new(env!("CARGO_BIN_EXE_castor"));
    // The child must die with the test even if the test panics before
    // `child.wait()`, so its state-dir handles release and the TempDirGuard
    // can remove the dir on Windows.
    cmd.kill_on_drop(true);
    cmd.stdin(Stdio::piped());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    cmd.env_clear();
    if let Ok(path) = std::env::var("PATH") {
        cmd.env("PATH", path);
    }
    cmd.env("CASTOR_STATE_DIR", state_dir.to_str().unwrap());
    cmd.env("CASTOR_DISABLE_DAEMONS", "1");
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().expect("failed to spawn castor binary");
    let stdout = child.stdout.take().expect("no stdout");
    let stdin = child.stdin.take().expect("no stdin");
    (
        state_guard,
        child,
        tokio::io::BufReader::new(stdout),
        stdin,
    )
}

async fn send_line(stdin: &mut tokio::process::ChildStdin, line: &str) {
    use tokio::io::AsyncWriteExt;
    stdin
        .write_all(format!("{line}\n").as_bytes())
        .await
        .expect("failed to write to stdin");
    stdin.flush().await.expect("failed to flush stdin");
}

async fn read_jsonrpc_line(
    reader: &mut tokio::io::BufReader<tokio::process::ChildStdout>,
) -> Value {
    use tokio::io::AsyncBufReadExt;
    let mut line = String::new();
    reader
        .read_line(&mut line)
        .await
        .expect("failed to read stdout line");
    let trimmed = line.trim();
    assert!(
        !trimmed.is_empty(),
        "stdout must not contain blank lines (JSON-RPC purity)"
    );
    let v: Value = serde_json::from_str(trimmed)
        .unwrap_or_else(|e| panic!("stdout line is not valid JSON: {trimmed:?} ({e})"));
    assert!(
        v.get("jsonrpc").is_some(),
        "every stdout line must be a JSON-RPC object, got: {v}"
    );
    v
}

#[tokio::test]
async fn stdio_purity_initialize_and_tools_list() {
    let (_state_guard, mut child, mut reader, mut stdin) =
        spawn(&[("CASTOR_SYNC_TIMEOUT_SECS", "0")]);

    // 1. initialize
    send_line(&mut stdin, INITIALIZE).await;
    let init_resp = read_jsonrpc_line(&mut reader).await;
    assert_eq!(init_resp["id"], json!(1));
    assert!(
        init_resp.get("result").is_some(),
        "initialize must return a result, got: {init_resp}"
    );

    // 2. notifications/initialized
    send_line(&mut stdin, INITIALIZED).await;

    // 3. tools/list
    send_line(
        &mut stdin,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#,
    )
    .await;
    let list_resp = read_jsonrpc_line(&mut reader).await;
    assert_eq!(list_resp["id"], json!(2));
    let tools = list_resp["result"]["tools"]
        .as_array()
        .expect("tools/list result must contain a tools array");
    let names: Vec<&str> = tools
        .iter()
        .map(|t| t["name"].as_str().unwrap_or(""))
        .collect();
    let expected: Vec<String> = castor::mcp::TOOL_BASE_NAMES
        .iter()
        .map(|b| format!("{}_{b}", castor::mcp::DEFAULT_TOOL_PREFIX))
        .collect();
    assert_eq!(
        names, expected,
        "tools/list over stdio must match manifest constants"
    );

    // 4. tools/call coworker → real dispatch response
    send_line(
        &mut stdin,
        &format!(
            r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"{}_{}","arguments":{{"prompt":"hello test","cwd":{}}}}}}}"#,
            castor::mcp::DEFAULT_TOOL_PREFIX,
            castor::mcp::TOOL_COWORKER,
            serde_json::to_string(&test_dispatch_cwd()).unwrap()
        ),
    )
    .await;
    let call_resp = read_jsonrpc_line(&mut reader).await;
    assert_eq!(call_resp["id"], json!(3));
    let text = call_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or("");
    assert!(
        text.contains("Castor Task Queued"),
        "coworker dispatch must return the background ack, got: {text}"
    );

    // Close stdin → server should exit cleanly.
    drop(stdin);
    let status = child.wait().await.expect("failed to wait for child");
    assert!(
        status.success(),
        "castor must exit cleanly after stdin closes, got: {status}"
    );
}

#[tokio::test]
async fn stdio_purity_tool_prefix_env_override() {
    let (_state_guard, mut child, mut reader, mut stdin) =
        spawn(&[("CASTOR_TOOL_PREFIX", "acme")]);

    send_line(&mut stdin, INITIALIZE).await;
    let _ = read_jsonrpc_line(&mut reader).await;
    send_line(&mut stdin, INITIALIZED).await;
    send_line(
        &mut stdin,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}"#,
    )
    .await;
    let list_resp = read_jsonrpc_line(&mut reader).await;
    let names: Vec<&str> = list_resp["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(
        names,
        vec!["acme_coworker", "acme_task", "acme_server"],
        "CASTOR_TOOL_PREFIX must override the tool-name prefix"
    );

    drop(stdin);
    let _ = child.wait().await;
}

#[tokio::test]
async fn default_subcommand_is_mcp_server() {
    let (_state_guard, mut child, mut reader, mut stdin) = spawn(&[]);

    send_line(&mut stdin, INITIALIZE).await;
    let init_resp = read_jsonrpc_line(&mut reader).await;
    assert_eq!(init_resp["id"], json!(1));
    assert!(
        init_resp.get("result").is_some(),
        "default subcommand must serve the MCP server, got: {init_resp}"
    );

    drop(stdin);
    let status = child.wait().await.expect("failed to wait for child");
    assert!(status.success());
}

#[tokio::test]
async fn stdio_task_status_and_cancel() {
    let (_state_guard, mut child, mut reader, mut stdin) =
        spawn(&[("CASTOR_SYNC_TIMEOUT_SECS", "0")]);

    send_line(&mut stdin, INITIALIZE).await;
    let _ = read_jsonrpc_line(&mut reader).await;
    send_line(&mut stdin, INITIALIZED).await;

    // 1. Dispatch a task
    send_line(
        &mut stdin,
        &format!(
            r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"castor_coworker","arguments":{{"prompt":"check task test","cwd":{}}}}}}}"#,
            serde_json::to_string(&test_dispatch_cwd()).unwrap()
        ),
    )
    .await;
    let call_resp = read_jsonrpc_line(&mut reader).await;
    let text = call_resp["result"]["content"][0]["text"].as_str().unwrap();
    let task_id = text
        .split("/task/")
        .nth(1)
        .and_then(|s| s.split('/').next())
        .expect("must have task id in wait command");

    // 2. Query task status
    send_line(
        &mut stdin,
        &format!(
            r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"castor_task","arguments":{{"action":"status","task_id":"{task_id}"}}}}}}"#
        ),
    )
    .await;
    let status_resp = read_jsonrpc_line(&mut reader).await;
    let status_text = status_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(
        status_text.contains(task_id),
        "status response must mention task_id"
    );

    // 3. Cancel task
    send_line(
        &mut stdin,
        &format!(
            r#"{{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{{"name":"castor_task","arguments":{{"action":"cancel","task_id":"{task_id}"}}}}}}"#
        ),
    )
    .await;
    let cancel_resp = read_jsonrpc_line(&mut reader).await;
    let cancel_text = cancel_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    assert!(
        cancel_text.contains("cancelled"),
        "cancel response must confirm cancellation, got: {cancel_text}"
    );

    // 4. Query stats
    send_line(
        &mut stdin,
        r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"castor_task","arguments":{"action":"stats"}}}"#,
    )
    .await;
    let stats_resp = read_jsonrpc_line(&mut reader).await;
    let stats_text = stats_resp["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        stats_text.contains("total_tasks"),
        "stats response must serialize Stats struct, got: {stats_text}"
    );

    drop(stdin);
    let status = child.wait().await.expect("child wait");
    assert!(status.success());
}

/// Regression (MCP stdout leak): `castor_server(action: "stop")` must
/// never write non-JSON bytes to stdout. The stop path spawns OS kill
/// helpers (`taskkill` on Windows, whose output starts with `SUCCESS: …`);
/// if such a child inherits the server's stdout — the JSON-RPC pipe — the
/// client fails with `invalid character 'S' looking for beginning of
/// value` and every subsequent call breaks. This drives a real `stop`
/// over stdio (with a recorded live engine pid so the kill path actually
/// runs) and asserts every stdout line remains a JSON-RPC object, and
/// that a follow-up call still parses.
#[tokio::test]
async fn stdio_purity_server_stop_never_leaks_child_output() {
    /// Kills the recorded sleeper on drop so an assertion failure mid-test
    /// can never leak a 60s orphan child.
    struct SleeperGuard(std::process::Child);
    impl Drop for SleeperGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let (state_guard, mut child, mut reader, mut stdin) =
        spawn(&[("CASTOR_SYNC_TIMEOUT_SECS", "0")]);
    let state_dir = state_guard.path().to_path_buf();

    // Record a live process as the engine so the stop path reaches the
    // recorded-tree kill (the taskkill / SIGKILL spawn under test). The
    // sleeper is a plain long-running child: the stop path kills it by
    // pid, so its own duration is irrelevant — it only has to outlive the
    // assertions below.
    let sleeper = if cfg!(windows) {
        std::process::Command::new("cmd")
            .args(["/c", "ping", "-n", "60", "127.0.0.1", ">nul"])
            .spawn()
            .unwrap()
    } else {
        std::process::Command::new("sleep")
            .arg("60")
            .spawn()
            .unwrap()
    };
    let sleeper = SleeperGuard(sleeper);
    std::fs::write(
        state_dir.join("engine.pid"),
        json!({"pid": sleeper.0.id()}).to_string(),
    )
    .unwrap();

    // initialize + initialized
    send_line(&mut stdin, INITIALIZE).await;
    let _ = read_jsonrpc_line(&mut reader).await;
    send_line(&mut stdin, INITIALIZED).await;

    // castor_server(action: "stop", force: true)
    send_line(
        &mut stdin,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"castor_server","arguments":{"action":"stop","force":true}}}"#,
    )
    .await;
    let resp = read_jsonrpc_line(&mut reader).await;
    assert_eq!(
        resp["id"],
        json!(2),
        "the stop response must be a JSON-RPC object, got: {resp}"
    );
    assert!(
        resp["result"].is_object() || resp["error"].is_object(),
        "stop must return a structured result or error, got: {resp}"
    );

    // A follow-up call must still parse: the leak's signature was that
    // ONE stray non-JSON byte broke every later response.
    send_line(
        &mut stdin,
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"castor_server","arguments":{"action":"status"}}}"#,
    )
    .await;
    let follow = read_jsonrpc_line(&mut reader).await;
    assert_eq!(follow["id"], json!(3), "follow-up call corrupted: {follow}");

    drop(sleeper);
    drop(stdin);
    let _ = child.wait().await;
}