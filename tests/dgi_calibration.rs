//! Live DGI calibration sweep against the configured serving engine.
//!
//! `#[ignore]`-gated: runs ONLY when explicitly invoked with `--ignored`,
//! because it requires a live OpenAI-compatible engine on the configured
//! base URL (default `http://127.0.0.1:18020/v1`, model `qwen4-35b-a3b`).
//!
//! It calls `castor::mcp::dgi::evaluate_configured_model_probe_with_metrics`
//! directly — the exact production probe path — so there is ZERO probe drift
//! between what this sweep measures and what the gatekeeper does in flight.
//!
//! For every prompt in `evals/dgi/calibration_balanced.json`,
//! `evals/dgi/field_eval.json`, and `src/mcp/dgi_anchors.json` it records the
//! verdict, raw log-odds margin, decode source, and latency, prints a complete
//! margin sweep table across twelve thresholds on BOTH splits plus exact
//! anchor accuracy, and writes the hash-stamped report to
//! `evals/dgi/calibration_results.json`.
//!
//! Run: `cargo test --test dgi_calibration -- --ignored --nocapture`

use std::time::{Duration, Instant};

use castor::mcp::dgi::{DgiVerdict, evaluate_configured_model_probe_with_metrics};
use serde_json::{Value, json};

/// Margin sweep thresholds (reject iff `delta_z > threshold`).
const SWEEP: &[f64] = &[
    -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0,
];

/// The shipped default reject margin this sweep is calibrated against
/// (`config::Config::dgi_reject_margin`).
const SHIPPED_MARGIN: f64 = 2.5;

/// One probed example with its raw verdict at the shipped margin.
#[derive(Clone)]
struct ProbeRecord {
    id: String,
    split: String,
    category: String,
    ground_truth: String,
    verdict_at_default: String,
    margin: f64,
    source: String,
    latency_ms: u64,
}

/// A dataset example as loaded from disk.
struct Example {
    id: String,
    prompt: String,
    label: String,
    category: String,
}

fn repo_root() -> std::path::PathBuf {
    // CARGO_MANIFEST_DIR is the crate root (tests/ is one level down).
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

fn load_examples(path: &std::path::Path) -> Vec<Example> {
    let raw =
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let val: Value =
        serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()));
    val["examples"]
        .as_array()
        .unwrap_or_else(|| panic!("{}: missing examples array", path.display()))
        .iter()
        .map(|e| Example {
            id: e["id"].as_str().expect("example id").to_string(),
            prompt: e["prompt"].as_str().expect("example prompt").to_string(),
            label: e["label"].as_str().expect("example label").to_string(),
            category: e["category"].as_str().unwrap_or("").to_string(),
        })
        .collect()
}

fn load_anchors(path: &std::path::Path) -> Vec<Example> {
    let raw =
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let val: Value =
        serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()));
    let obj = val["anchors"]
        .as_object()
        .unwrap_or_else(|| panic!("{}: missing anchors object", path.display()));
    obj.iter()
        .map(|(key, a)| Example {
            id: key.clone(),
            prompt: a["prompt"].as_str().expect("anchor prompt").to_string(),
            label: a["label"].as_str().expect("anchor label").to_string(),
            category: a["category"].as_str().unwrap_or("").to_string(),
        })
        .collect()
}

/// Verdict for one prompt at an arbitrary reject margin: re-derive the binary
/// decision from the recorded margin (`margin > threshold => REJECT`). This is
/// exactly the production decision rule in
/// `verdict_and_margin_from_top_logprobs`, so the sweep table needs only ONE
/// live probe per prompt.
/// Expected verdict string for a ground-truth label (`OVERLOADED` ground
/// truths expect a `REJECT` verdict — the gate's fail-fast action).
fn expected_verdict(ground_truth: &str) -> &'static str {
    if ground_truth == "OVERLOADED" {
        "REJECT"
    } else {
        "ADMIT"
    }
}

fn verdict_at(margin: f64, threshold: f64) -> &'static str {
    if margin > threshold {
        "REJECT"
    } else {
        "ADMIT"
    }
}

/// One split's confusion matrix at a threshold. Positive class = OVERLOADED.
struct Confusion {
    tp: usize,
    fp: usize,
    tn: usize,
    fn_: usize,
}

fn confusion(records: &[&ProbeRecord], threshold: f64) -> Confusion {
    let mut c = Confusion {
        tp: 0,
        fp: 0,
        tn: 0,
        fn_: 0,
    };
    for r in records {
        let predicted_reject = verdict_at(r.margin, threshold) == "REJECT";
        match (r.ground_truth == "OVERLOADED", predicted_reject) {
            (true, true) => c.tp += 1,
            (true, false) => c.fn_ += 1,
            (false, true) => c.fp += 1,
            (false, false) => c.tn += 1,
        }
    }
    c
}

fn precision(c: &Confusion) -> f64 {
    if c.tp + c.fp == 0 {
        f64::NAN
    } else {
        c.tp as f64 / (c.tp + c.fp) as f64
    }
}

fn recall(c: &Confusion) -> f64 {
    if c.tp + c.fn_ == 0 {
        f64::NAN
    } else {
        c.tp as f64 / (c.tp + c.fn_) as f64
    }
}

fn f1(c: &Confusion) -> f64 {
    let (p, r) = (precision(c), recall(c));
    if p.is_nan() || r.is_nan() || p + r == 0.0 {
        f64::NAN
    } else {
        2.0 * p * r / (p + r)
    }
}

/// False-reject rate: fraction of ADMIT ground truths wrongly rejected.
fn false_reject_rate(c: &Confusion) -> f64 {
    if c.fp + c.tn == 0 {
        f64::NAN
    } else {
        c.fp as f64 / (c.fp + c.tn) as f64
    }
}

fn fmt3(v: f64) -> String {
    if v.is_nan() {
        "  n/a".to_string()
    } else {
        format!("{v:.3}")
    }
}

fn print_sweep_table(name: &str, records: &[&ProbeRecord]) {
    println!("\n=== margin sweep: {name} (n={}) ===", records.len());
    println!(
        "{:>8} | {:>3} {:>3} {:>3} {:>3} | {:>6} {:>6} {:>6} {:>7}",
        "margin", "TP", "FP", "TN", "FN", "prec", "rec", "f1", "frr"
    );
    for &t in SWEEP {
        let c = confusion(records, t);
        println!(
            "{:>8.2} | {:>3} {:>3} {:>3} {:>3} | {:>6} {:>6} {:>6} {:>7}",
            t,
            c.tp,
            c.fp,
            c.tn,
            c.fn_,
            fmt3(precision(&c)),
            fmt3(recall(&c)),
            fmt3(f1(&c)),
            fmt3(false_reject_rate(&c)),
        );
    }
}

fn sweep_row(name: &str, records: &[&ProbeRecord], threshold: f64) -> Value {
    let c = confusion(records, threshold);
    json!({
        "split": name,
        "margin": threshold,
        "tp": c.tp, "fp": c.fp, "tn": c.tn, "fn": c.fn_,
        "precision": precision(&c),
        "recall": recall(&c),
        "f1": f1(&c),
        "false_reject_rate": false_reject_rate(&c),
    })
}

/// Minimal dependency-free SHA-256 (same implementation pinned in the
/// `dgi_anchors_fixture_integrity` unit test) for hash-stamping the report.
fn sha256_hex(input: &str) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = input.as_bytes().to_vec();
    let bit_len = (msg.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks(64) {
        let mut w = [0u32; 64];
        for (i, word) in chunk.chunks(4).enumerate() {
            w[i] = u32::from_be_bytes(word.try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

/// Probe every example sequentially against the live engine at the shipped
/// reject margin, recording verdict + raw margin + latency.
async fn probe_split(
    cfg: &castor::config::Config,
    http: &reqwest::Client,
    examples: &[Example],
    split: &str,
) -> Vec<ProbeRecord> {
    let mut out = Vec::with_capacity(examples.len());
    for (i, ex) in examples.iter().enumerate() {
        let started = Instant::now();
        let eval = evaluate_configured_model_probe_with_metrics(
            cfg,
            cfg.model.as_deref().expect("calibration pins a model"),
            &ex.prompt,
            http,
        )
            .await
            .unwrap_or_else(|e| panic!("probe {} ({}) failed: {e}", ex.id, split));
        let latency_ms = started.elapsed().as_millis() as u64;
        let margin = eval.margin.unwrap_or(f64::NAN);
        let verdict = match &eval.verdict {
            DgiVerdict::Admit => "ADMIT",
            DgiVerdict::Reject(_) => "REJECT",
        };
        out.push(ProbeRecord {
            id: ex.id.clone(),
            split: split.to_string(),
            category: ex.category.clone(),
            ground_truth: ex.label.clone(),
            verdict_at_default: verdict.to_string(),
            margin,
            source: eval.source.to_string(),
            latency_ms,
        });
        if (i + 1) % 20 == 0 || i + 1 == examples.len() {
            println!("  probed {}/{} of {split}", i + 1, examples.len());
        }
    }
    out
}

fn record_json(r: &ProbeRecord) -> Value {
    json!({
        "id": r.id,
        "split": r.split,
        "category": r.category,
        "ground_truth": r.ground_truth,
        "verdict": r.verdict_at_default,
        "margin": r.margin,
        "source": r.source,
        "latency_ms": r.latency_ms,
    })
}

fn median_p95(values: &mut [u64]) -> (u64, u64, u64) {
    values.sort_unstable();
    if values.is_empty() {
        return (0, 0, 0);
    }
    let p50 = values[values.len() / 2];
    let p95 = values[((values.len() as f64 * 0.95).ceil() as usize).saturating_sub(1)];
    (p50, p95, values[0])
}

#[tokio::test]
#[ignore = "live-engine sweep: requires the configured serving engine (cargo test --test dgi_calibration -- --ignored --nocapture)"]
async fn live_dgi_calibration_sweep() {
    let root = repo_root();
    let calibration = load_examples(&root.join("evals/dgi/calibration_balanced.json"));
    let field = load_examples(&root.join("evals/dgi/field_eval.json"));
    let anchors = load_anchors(&root.join("src/mcp/dgi_anchors.json"));
    println!(
        "loaded {} calibration + {} field + {} anchors",
        calibration.len(),
        field.len(),
        anchors.len()
    );
    assert_eq!(calibration.len(), 100);
    assert_eq!(field.len(), 79);
    assert_eq!(anchors.len(), 24);

    // Configured engine: the live Castor defaults (isolated state dir so no
    // user config leaks in), overridden to the documented sweep target.
    let loaded = castor::config::load_isolated_defaults().expect("default config loads");
    let mut cfg = loaded.config;
    cfg.base_url = Some("http://127.0.0.1:18020/v1".into());
    cfg.model = Some("qwen4-35b-a3b".into());
    cfg.dgi_reasoning_effort = "none".into();
    cfg.dgi_fail_open = false;
    cfg.dgi_reject_margin = SHIPPED_MARGIN;
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(120))
        .build()
        .expect("reqwest client");

    println!(
        "probing calibration_balanced ({} prompts)...",
        calibration.len()
    );
    let cal_records = probe_split(&cfg, &http, &calibration, "calibration_balanced").await;
    println!("probing field_eval ({} prompts)...", field.len());
    let fld_records = probe_split(&cfg, &http, &field, "field_eval").await;
    println!("probing anchors ({} prompts)...", anchors.len());
    let anchor_records = probe_split(&cfg, &http, &anchors, "anchors").await;

    let all: Vec<ProbeRecord> = cal_records
        .iter()
        .chain(fld_records.iter())
        .chain(anchor_records.iter())
        .cloned()
        .collect();
    let mut latencies: Vec<u64> = all.iter().map(|r| r.latency_ms).collect();
    let (p50_ms, p95_ms, min_ms) = median_p95(&mut latencies);

    // --- Margin sweep tables -------------------------------------------------
    let cal_refs: Vec<&ProbeRecord> = cal_records.iter().collect();
    let fld_refs: Vec<&ProbeRecord> = fld_records.iter().collect();
    print_sweep_table("calibration_balanced", &cal_refs);
    print_sweep_table("field_eval", &fld_refs);

    // --- Anchor accuracy (exact 24/24 check at the shipped margin) ----------
    let anchor_correct = anchor_records
        .iter()
        .filter(|r| r.verdict_at_default == expected_verdict(&r.ground_truth))
        .count();
    println!(
        "\n=== anchor accuracy at margin {SHIPPED_MARGIN}: {anchor_correct}/{} ===",
        anchor_records.len()
    );
    for r in &anchor_records {
        let ok = r.verdict_at_default == expected_verdict(&r.ground_truth);
        if !ok {
            println!(
                "  MISS {}: gt={} expected={} verdict={} margin={:.3}",
                r.id,
                r.ground_truth,
                expected_verdict(&r.ground_truth),
                r.verdict_at_default,
                r.margin
            );
        }
    }

    // --- Summary table + report ----------------------------------------------
    let summary_table: Vec<Value> = SWEEP
        .iter()
        .flat_map(|&t| {
            [
                sweep_row("calibration_balanced", &cal_refs, t),
                sweep_row("field_eval", &fld_refs, t),
            ]
        })
        .collect();

    // Best-F1 margin per split (for the calibration verdict printed below).
    let best = |refs: &[&ProbeRecord]| -> (f64, f64) {
        let mut best_t = SWEEP[0];
        let mut best_f1 = f64::NEG_INFINITY;
        for &t in SWEEP {
            let f = f1(&confusion(refs, t));
            if !f.is_nan() && f > best_f1 {
                best_f1 = f;
                best_t = t;
            }
        }
        (best_t, best_f1)
    };
    let (cal_best_t, cal_best_f1) = best(&cal_refs);
    let (fld_best_t, fld_best_f1) = best(&fld_refs);
    println!(
        "\nbest-F1 margins: calibration_balanced {:.2} (f1 {}), field_eval {:.2} (f1 {})",
        cal_best_t,
        fmt3(cal_best_f1),
        fld_best_t,
        fmt3(fld_best_f1)
    );

    let report = json!({
        "rubric_sha256": sha256_hex(castor::mcp::dgi::classify_rubric()),
        "probe_shape_sha256": sha256_hex(&serde_json::to_string(&json!({
            "max_tokens": 1,
            "temperature": 0,
            "logprobs": true,
            "top_logprobs": 20,
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": false},
            "response_format": null,
        })).expect("serialize probe shape")),
        "engine": "strata",
        "model": "qwen4-35b-a3b",
        "base_url": "http://127.0.0.1:18020/v1",
        "dgi_reasoning_effort": "none",
        "dgi_fail_open": false,
        "shipped_reject_margin": SHIPPED_MARGIN,
        "best_f1_margin": {"calibration_balanced": cal_best_t, "field_eval": fld_best_t},
        "date": chrono::Utc::now().to_rfc3339(),
        "latency_ms": {"p50": p50_ms, "p95": p95_ms, "min": min_ms, "n": all.len()},
        "anchor_accuracy": {"correct": anchor_correct, "total": anchor_records.len()},
        "summary_table": summary_table,
        "per_example": all.iter().map(record_json).collect::<Vec<_>>(),
    });

    let out_path = root.join("evals/dgi/calibration_results.json");
    let text = serde_json::to_string_pretty(&report).expect("serialize report");
    std::fs::write(&out_path, format!("{text}\n")).expect("write calibration_results.json");
    println!("\nwrote {} ({} probes)", out_path.display(), all.len());
    println!(
        "latency: p50 {p50_ms} ms, p95 {p95_ms} ms (min {min_ms} ms) over {} probes",
        all.len()
    );
    // The 24/24 anchor gate runs LAST so the full report is always captured,
    // even when the sweep exposes anchor regressions.
    assert_eq!(
        anchor_correct,
        anchor_records.len(),
        "anchor accuracy must be exact 24/24"
    );
}
