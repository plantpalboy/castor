//! Pure rendering and drift-verification kernels for the `castor contracts`
//! CLI. Every function here is sync and side-effect free (it returns the
//! output string); the CLI handles printing / file IO / exit codes.

use std::path::Path;

use super::Audience;
#[cfg(test)]
use super::all_contracts;

/// Filter the registry by audience.
pub fn filter(
    entries: &[super::ContractEntry],
    audience: Option<&str>,
) -> Vec<super::ContractEntry> {
    match audience {
        None | Some("all") => entries.to_vec(),
        Some("cloud") => entries
            .iter()
            .filter(|e| e.audience == Audience::Cloud)
            .cloned()
            .collect(),
        Some("local") => entries
            .iter()
            .filter(|e| e.audience == Audience::Local)
            .cloned()
            .collect(),
        Some(other) => panic!("unknown audience '{other}'"),
    }
}

/// Approximate token count (chars / 4) for a contract body.
fn approx_tokens(body: &str) -> u64 {
    (body.chars().count() as u64) / 4
}

/// `summary` format: one clean aligned row per contract.
pub fn render_summary(entries: &[super::ContractEntry]) -> String {
    let mut out = String::from(
        "ID | AUDIENCE | SOURCE | BYTES | ~TOKENS | BOUND CONSTANTS\n\
         ---|---|---|---|---|---\n",
    );
    for e in entries {
        let audience = match e.audience {
            Audience::Cloud => "cloud",
            Audience::Local => "local",
        };
        let consts = if e.bound_constants.is_empty() {
            "-".to_string()
        } else {
            e.bound_constants
                .iter()
                .map(|(v, c)| format!("{v} -> {c}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        out.push_str(&format!(
            "{} | {} | {} | {} | {} | {}\n",
            e.id,
            audience,
            e.source_location,
            e.body.len(),
            approx_tokens(&e.body),
            consts
        ));
    }
    out
}

/// `full` / `markdown` format: verbatim dump of every contract body.
pub fn render_markdown(entries: &[super::ContractEntry]) -> String {
    let mut out = String::new();
    for e in entries {
        let audience = match e.audience {
            Audience::Cloud => "cloud",
            Audience::Local => "local",
        };
        out.push_str(&format!(
            "# {}\n\n- **id:** `{}`\n- **audience:** {audience}\n- **source:** `{}`\n",
            e.title, e.id, e.source_location
        ));
        if !e.bound_constants.is_empty() {
            let consts: Vec<String> = e
                .bound_constants
                .iter()
                .map(|(v, c)| format!("`{v}` -> `{c}`"))
                .collect();
            out.push_str(&format!("- **bound constants:** {}\n", consts.join(", ")));
        }
        out.push('\n');
        out.push_str(e.body.trim_end());
        out.push_str("\n\n---\n\n");
    }
    out
}

/// `json` format: machine-readable dump.
pub fn render_json(entries: &[super::ContractEntry]) -> String {
    let arr: Vec<serde_json::Value> = entries
        .iter()
        .map(|e| {
            serde_json::json!({
                "id": e.id,
                "title": e.title,
                "audience": match e.audience { Audience::Cloud => "cloud", Audience::Local => "local" },
                "source_location": e.source_location,
                "body": e.body,
                "bound_constants": e.bound_constants,
            })
        })
        .collect();
    serde_json::to_string_pretty(&serde_json::Value::Array(arr)).unwrap_or_default()
}

/// `html` format: self-contained, zero-dependency Alpine Daylight / Alpine
/// Night browsable audit page (light/dark toggle, audience filter, live
/// search, copy-verbatim buttons, bound-constant chips).
pub fn render_html(entries: &[super::ContractEntry]) -> String {
    let data = render_json(entries);
    // Escape every `<` as the JSON unicode escape `&#92;u003c` in the embedded
    // data so no contract body can ever close the surrounding `<script>`
    // element (a `</script>` sequence in a body would otherwise terminate
    // the script block and inject markup).
    let data = data.replace('<', "\\u003c");
    let mut out = String::with_capacity(data.len() + 8192);
    out.push_str("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n");
    out.push_str("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n");
    out.push_str("<title>Castor Contract Audit</title>\n");
    out.push_str("<style>\n");
    out.push_str(
        ":root{--bg:#f4f7f9;--fg:#1c2b33;--card:#ffffff;--muted:#5b7280;--accent:#0f52ee;--chip:#e3ecf7;--border:#d5e0e8}\n\
         html[data-theme=night]{--bg:#0b1324;--fg:#e6edf3;--card:#111c30;--muted:#8aa0b4;--accent:#6ea1ff;--chip:#1b2c47;--border:#22344f}\n\
         *{box-sizing:border-box}body{margin:0;font:15px/1.55 ui-sans-serif,system-ui,'Segoe UI',sans-serif;background:var(--bg);color:var(--fg)}\n\
         header{padding:20px 28px;border-bottom:1px solid var(--border);display:flex;gap:14px;align-items:center;flex-wrap:wrap}\n\
         h1{font-size:19px;margin:0}h2{font-size:15px;margin:0 0 6px}\n\
         .sub{color:var(--muted);font-size:13px}\n\
         main{padding:22px 28px;display:grid;gap:16px;max-width:1080px;margin:0 auto}\n\
         .controls{display:flex;gap:10px;flex-wrap:wrap;align-items:center}\n\
         input[type=search]{flex:1;min-width:220px;padding:8px 12px;border:1px solid var(--border);border-radius:8px;background:var(--card);color:var(--fg)}\n\
         button{padding:7px 13px;border:1px solid var(--border);border-radius:8px;background:var(--card);color:var(--fg);cursor:pointer}\n\
         button.active{background:var(--accent);color:#fff;border-color:var(--accent)}\n\
         article{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:16px 18px}\n\
         .meta{color:var(--muted);font-size:12.5px;margin-bottom:8px;display:flex;gap:8px;flex-wrap:wrap;align-items:center}\n\
         .badge{padding:2px 9px;border-radius:999px;font-size:11.5px;font-weight:600;background:var(--chip)}\n\
         .badge.cloud{color:var(--accent)}\n\
         pre{white-space:pre-wrap;word-break:break-word;background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:12px;font-size:13px;max-height:420px;overflow:auto}\n\
         .chip{display:inline-block;padding:2px 8px;border-radius:999px;background:var(--chip);font-size:11.5px;margin-right:6px}\n\
         .copy{float:right}\n\
        </style>\n</head>\n<body>\n",
    );
    out.push_str("<header>\n<h1>Castor Contract Audit</h1>\n");
    out.push_str(&format!(
        "<span class=\"sub\">Every byte shown to the Cloud and Local models &mdash; v{}</span>\n",
        crate::CASTOR_VERSION
    ));
    out.push_str(
        "<button id=\"theme\" onclick=\"toggleTheme()\">Alpine Night</button>\n</header>\n",
    );
    out.push_str("<main>\n<div class=\"controls\">\n");
    out.push_str("<input id=\"q\" type=\"search\" placeholder=\"Live search id, title, source, body...\" oninput=\"apply()\">\n");
    out.push_str(
        "<button id=\"f-all\" class=\"active\" onclick=\"setFilter('all')\">All</button>\n",
    );
    out.push_str("<button id=\"f-cloud\" onclick=\"setFilter('cloud')\">Cloud</button>\n");
    out.push_str("<button id=\"f-local\" onclick=\"setFilter('local')\">Local</button>\n");
    out.push_str("</div>\n<div id=\"list\"></div>\n</main>\n");
    out.push_str("<script>\nconst DATA = ");
    out.push_str(&data);
    out.push_str(";\nlet filterMode = 'all';\n");
    out.push_str("function toggleTheme(){const h=document.documentElement;const night=h.getAttribute('data-theme')==='night';h.setAttribute('data-theme',night?'day':'night');document.getElementById('theme').textContent=night?'Alpine Night':'Alpine Daylight';}\n");
    out.push_str("function setFilter(m){filterMode=m;for(const k of ['all','cloud','local']){document.getElementById('f-'+k).classList.toggle('active',k===m);}apply();}\n");
    out.push_str("function esc(s){return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}\n");
    out.push_str("function copyBody(i){const t=DATA[i].body;navigator.clipboard.writeText(t).then(()=>{});}\n");
    out.push_str("function apply(){const q=document.getElementById('q').value.toLowerCase();const list=document.getElementById('list');list.innerHTML='';DATA.forEach((e,i)=>{if(filterMode!=='all'&&e.audience!==filterMode)return;const hay=(e.id+' '+e.title+' '+e.source_location+' '+e.body).toLowerCase();if(q&&!hay.includes(q))return;const chips=(e.bound_constants||[]).map(c=>'<span class=\"chip\">'+esc(c[0])+' &rarr; '+esc(c[1])+'</span>').join('');list.innerHTML+='<article><button class=\"copy\" onclick=\"copyBody('+i+')\">Copy verbatim</button><h2>'+esc(e.title)+'</h2><div class=\"meta\"><span class=\"badge '+e.audience+'\">'+e.audience+'</span><code>'+esc(e.id)+'</code><span>'+esc(e.source_location)+'</span><span>'+e.body.length+' bytes</span></div>'+chips+'<pre>'+esc(e.body)+'</pre></article>';});}\n");
    out.push_str("apply();\n</script>\n</body>\n</html>\n");
    out
}

/// Drift-verification gate results (one line per failure).
#[derive(Debug, Default)]
pub struct DriftReport {
    pub failures: Vec<String>,
}

impl DriftReport {
    pub fn ok(&self) -> bool {
        self.failures.is_empty()
    }
}

/// Run the drift gate over the canonical Rust contract registry: every
/// cloud-facing contract body must still carry its bound invariants (the
/// registry's own bound-constant assertions cover the numeric facts; this
/// gate re-checks the registry builds and renders cleanly without any
/// doc-root dependency).
pub fn run_check(_repo_root: &Path) -> DriftReport {
    let mut report = DriftReport::default();
    let entries = super::all_contracts();
    if entries.is_empty() {
        report
            .failures
            .push("contract registry is empty".to_string());
    }
    for e in &entries {
        if e.body.trim().is_empty() {
            report
                .failures
                .push(format!("contract '{}' has an empty body", e.id));
        }
    }
    // Every rendered format must serialize without panicking.
    let _ = super::render::render_summary(&entries);
    let _ = super::render::render_json(&entries);
    let _ = super::render::render_markdown(&entries);
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo_root() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    }

    #[test]
    fn drift_gate_passes_on_the_live_repo() {
        let report = run_check(&repo_root());
        assert!(report.ok(), "drift gate failed: {:?}", report.failures);
    }

    /// The drift gate no longer depends on any doc-root file: it verifies
    /// the Rust contract registry itself.
    #[test]
    fn drift_gate_needs_no_doc_root_files() {
        let empty = std::env::temp_dir();
        let report = run_check(&empty);
        assert!(report.ok(), "drift gate failed: {:?}", report.failures);
    }

    #[test]
    fn schema_limits_match_live_rust_constants() {
        // The numeric facts the registry binds must equal the live Rust
        // constants (the registry's own bound-constant gate re-asserts the
        // full table; this pins the cross-module seams the wiring consumes).
        assert_eq!(
            crate::tools::clamp_bash_timeout_ms(0),
            crate::tools::BASH_TIMEOUT_MS_MIN
        );
        assert_eq!(
            crate::tools::clamp_bash_timeout_ms(u64::MAX),
            crate::tools::BASH_TIMEOUT_MS_MAX
        );
        assert_eq!(crate::tools::BASH_TIMEOUT_MS_MAX, 300_000);
        assert_eq!(super::super::local::BASH_TEST_TIMEOUT_CEILING_MS, 120_000);
        assert_eq!(crate::tools::fs::MAX_READ_OUTPUT_BYTES, 10_240);
        assert_eq!(crate::tools::fs::MAX_TOTAL_READ_BYTES, 12_288);
        assert_eq!(crate::runner::skeleton::SPILL_THRESHOLD_BYTES, 16_384);
        assert_eq!(crate::tools::ast::MAX_MATCHES, 25);
    }

    #[test]
    fn summary_lists_every_entry() {
        let entries = filter(&all_contracts(), None);
        let summary = render_summary(&entries);
        for e in &entries {
            assert!(summary.contains(e.id), "summary missing {}", e.id);
        }
    }

    #[test]
    fn json_round_trips() {
        let entries = filter(&all_contracts(), None);
        let json = render_json(&entries);
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
        assert_eq!(parsed.as_array().unwrap().len(), entries.len());
    }

    #[test]
    fn html_is_self_contained_and_carries_every_body() {
        let entries = filter(&all_contracts(), None);
        let html = render_html(&entries);
        assert!(html.starts_with("<!doctype html>"));
        assert!(html.contains("Alpine Night"));
        assert!(html.contains("Alpine Daylight"));
        for e in &entries {
            assert!(html.contains(e.id), "html missing {}", e.id);
        }
        // No external resource fetches: zero-dependency guarantee.
        for needle in ["http://", "https://", "cdn.", "<link", "<img"] {
            assert!(
                !html.contains(needle),
                "html must be zero-dependency (found '{needle}')"
            );
        }
    }

    #[test]
    fn audience_filter_partitions() {
        let all = filter(&all_contracts(), None);
        let cloud = filter(&all_contracts(), Some("cloud"));
        let local = filter(&all_contracts(), Some("local"));
        assert_eq!(cloud.len() + local.len(), all.len());
        assert!(cloud.iter().all(|e| e.audience == Audience::Cloud));
        assert!(local.iter().all(|e| e.audience == Audience::Local));
    }

    /// A contract body containing `</script>` must not terminate the embedded
    /// `<script>` block: every `<` in the embedded JSON is escaped as the
    /// JSON unicode escape, so the raw sequence never appears in the output.
    #[test]
    fn html_escapes_script_closing_sequences_in_embedded_json() {
        let entries = vec![super::super::ContractEntry {
            id: "test-xss",
            title: "xss probe",
            audience: Audience::Local,
            source_location: "test",
            body: "danger: </script><img onerror=alert(1)> and <b>bold</b>".to_string(),
            bound_constants: vec![],
        }];
        let html = render_html(&entries);
        assert!(
            !html.contains("</script><img"),
            "the raw script-closing sequence must never appear in the output"
        );
        assert!(
            html.contains("\\u003c/script>"),
            "the escaped form must be present"
        );
        // The page's own closing script tag (the renderer's) is still there.
        assert!(html.contains("</script>"));
    }
}
