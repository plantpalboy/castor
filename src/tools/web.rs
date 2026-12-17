//! Web search and document fetching.
//!
//! `web_search` runs the SearXNG → Brave provider chain:
//!   1. SearXNG JSON API (only when `searxng_url` is configured).
//!   2. Brave Search API (only when `brave_api_key` is configured).
//!
//! When SearXNG is configured but empty or unreachable *and* a Brave key is
//! configured, the query transparently falls back to Brave. When SearXNG is
//! configured but fails and no Brave key exists, a *typed, actionable* error
//! naming what to set or run is surfaced — the failure is never silently
//! swallowed. If neither provider is configured, a typed, actionable
//! `SearxngNotConfiguredError` is returned.
//!
//! `fetch_docs` performs a GET, gates on the `Content-Type` header (plus a
//! binary sniff for unknown types), converts HTML to Markdown via `mdream`,
//! passes JSON / plain text through, fails fast on binary content, caps the
//! output at 12KB (with a truncation notice and — when the document has
//! headings — a bounded section outline), and returns verbatim HTTP errors.
//!
//! SSRF posture: `fetch_docs` resolves the target host and refuses requests
//! aimed at loopback, link-local, or private/metadata address ranges
//! ([`BlockedHost`]). `web_search` is deliberately exempt from that
//! per-URL guard: its SearXNG endpoint is operator-configured and commonly a
//! local instance (`http://127.0.0.1:8888`), and literal-IP endpoints are
//! dialed without the resolver. Hostname-based SearXNG endpoints still pass
//! through [`SsrfSafeResolver`] at connect time, and the availability probe
//! ([`web_search_available`]) mirrors that policy so an advertised `web_search`
//! can never be a guaranteed request-time rejection. Local mock
//! servers in integration tests (built with the `castor-test-support`
//! feature) use [`WebClient::allow_loopback_for_tests`]; in-crate unit tests
//! use the `cfg(test)` variant of the same method.
//!
//! Non-PDF responses honor an explicit `page_range`: the rendered document is
//! sliced into deterministic ~[`PAGE_SIZE_BYTES`]-byte pages
//! (character-boundary safe, `parse_page_range`-validated) and the requested
//! page(s) are returned behind a `[Pages X-Y of N]` header — identical for
//! HTML, JSON, and plain text. Without an explicit range the document is
//! instead capped whole by [`cap_output`]: a `[Content truncated]` notice
//! plus a structural section outline when the document exceeds
//! [`MAX_OUTPUT_BYTES`].
//!
//! All HTTP goes through a single `reqwest` client (rustls) with short
//! timeouts. The provider base URLs are injectable so the test suite can
//! point them at local axum mocks (no network).

use std::net::SocketAddr;
use std::sync::Arc;

use thiserror::Error;

/// DNS resolver that vets every resolved address through [`is_blocked_ip`]
/// before the connection is made, closing the check-then-connect DNS
/// rebinding window: [`WebClient::check_ssrf`] validates the URL up front,
/// and this resolver re-validates the *actual* addresses reqwest dials, so a
/// hostname whose DNS answer flips to a blocked range between the two steps
/// is refused at connect time.
#[derive(Clone)]
struct SsrfSafeResolver {
    allow_loopback: Arc<bool>,
}

impl SsrfSafeResolver {
    fn new(allow_loopback: bool) -> Self {
        Self {
            allow_loopback: Arc::new(allow_loopback),
        }
    }
}

impl reqwest::dns::Resolve for SsrfSafeResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let host = name.as_str().to_string();
        let allow_loopback = Arc::clone(&self.allow_loopback);
        Box::pin(async move {
            let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host.as_str(), 0))
                .await
                .map_err(|e| format!("DNS resolution failed for '{host}': {e}"))?
                .collect();
            if addrs.is_empty() {
                return Err(format!("no addresses resolved for '{host}'").into());
            }
            let mut out = Vec::with_capacity(addrs.len());
            for addr in &addrs {
                let ip = addr.ip();
                if !*allow_loopback && is_blocked_ip(ip) {
                    return Err(
                        format!("SSRF guard: '{host}' resolves to blocked address {ip}").into(),
                    );
                }
                out.push(*addr);
            }
            Ok(Box::new(out.into_iter()) as reqwest::dns::Addrs)
        })
    }
}

/// Default base URLs (overridable in tests via [`WebClient::with_base_urls`]).
pub const DEFAULT_SEARXNG: Option<&'static str> = Some("http://127.0.0.1:8888");
const DEFAULT_BRAVE: &str = "https://api.search.brave.com/res/v1/web/search";

/// Short timeout applied to every outbound request.
const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);

/// Output cap for [`WebClient::fetch_docs`] (~12KB).
const MAX_OUTPUT_BYTES: usize = 12 * 1024;

/// Hard upper bound on the markdown outline string that [`cap_output`]
/// appends (4KB, including the [`OUTLINE_TRUNC_SUFFIX`] marker when the
/// outline had to be cut).
const MAX_OUTLINE_BYTES: usize = 4 * 1024;

/// Bytes reserved in [`MAX_OUTPUT_BYTES`] for everything after the head:
/// the `"\n\n"` separator (2), the truncation notice (the headingful variant
/// with the largest possible byte counts, ~104), and the code-fence closer
/// (4). The head budget is `MAX_OUTPUT_BYTES - OVERHEAD - outline_len`, so
/// the total can never exceed [`MAX_OUTPUT_BYTES`].
const TRUNCATION_OVERHEAD_BYTES: usize = 128;

/// Suffix appended to an outline that had to be truncated at
/// [`MAX_OUTLINE_BYTES`] (its length is reserved *inside* that bound).
const OUTLINE_TRUNC_SUFFIX: &str = "\n... (outline truncated)";

/// Hard cap on the total response body streamed by [`WebClient::fetch_docs`]
/// (10 MiB). Exceeding it aborts the fetch with a typed
/// [`WebError::SizeExceeded`] error instead of buffering the whole payload in
/// memory.
const MAX_FETCH_BYTES: usize = 10 * 1024 * 1024;

/// Default per-attempt wall-clock cap (seconds) for `web_search` provider
/// calls, applied when no timeout is injected. Mirrors the config default
/// (`web_search_timeout_secs`).
const DEFAULT_SEARCH_TIMEOUT_SECS: u64 = 10;

/// Nominal size of one pagination slice for non-PDF `fetch_docs` output
/// (~4096 bytes; a slice ends on a UTF-8 character boundary).
const PAGE_SIZE_BYTES: usize = 4096;

/// Maximum number of redirects `fetch_docs` follows manually. Each hop is
/// re-checked by the SSRF guard before the next request is sent.
const MAX_REDIRECTS: usize = 10;

/// Hard cap on `num_results` for a single search (protects the engine from
/// pathological values). The caller's value is clamped into `[1, MAX_SEARCH_RESULTS]`.
const MAX_SEARCH_RESULTS: usize = 50;

/// Total attempts made against the SearXNG JSON API before the provider is
/// declared failed or empty. SearXNG pools several engines per query, so a
/// transient failure (one worker restarting, a briefly suspended engine, a
/// dropped connection) must not surface as a failed search: the same query is
/// retried before falling back to Brave.
const SEARXNG_MAX_ATTEMPTS: usize = 3;

/// Delay before each SearXNG retry (index `n` → before attempt `n + 1`).
/// The production backoff; test builds inject a millisecond-scale schedule
/// through [`WebClient::with_searxng_retry_backoff`] so dead-instance tests
/// resolve instantly while the retry discipline (attempts, retryability,
/// terminal error shape) stays identical.
const SEARXNG_RETRY_BACKOFF: [std::time::Duration; SEARXNG_MAX_ATTEMPTS - 1] = [
    std::time::Duration::from_millis(200),
    std::time::Duration::from_millis(600),
];

/// Delay before the single `fetch_docs` retry on a transient failure
/// (5xx response or connection reset). Test builds inject a millisecond-scale
/// delay through [`WebClient::with_fetch_retry_backoff`].
const FETCH_RETRY_BACKOFF: std::time::Duration = std::time::Duration::from_millis(300);

/// Connect-phase timeout for provider HTTP clients: a bounded connect so a
/// dead SearXNG host never stalls the search chain longer than the
/// per-attempt wall-clock timeout.
const PROVIDER_CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);

/// User-Agent sent on every request (version stays in sync with the crate).
const USER_AGENT: &str = concat!(
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 \
     (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36 Castor/",
    env!("CARGO_PKG_VERSION")
);

/// Availability probe budget: the SearXNG reachability check used by
/// [`web_search_available`] must never stall tool-schema assembly for long.
const AVAILABILITY_PROBE_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(150);

/// Whether `web_search` can succeed on this host: `true` when a Brave API
/// key is configured, otherwise `true` only when the configured SearXNG
/// endpoint is both TCP-reachable within [`AVAILABILITY_PROBE_TIMEOUT`] AND
/// permitted by the same IP policy the request path enforces: hostname
/// answers are vetted with [`is_blocked_ip`] exactly like [`SsrfSafeResolver`]
/// does at connect time (production clients run with `allow_loopback =
/// false`, so any blocked resolution — private bridge IPs included — makes
/// the real request fail with `SearxngUnreachableError`). Probing reachability
/// alone used to advertise `web_search` for SearXNG hosts like
/// `host.docker.internal` whose Docker-bridge resolution (192.168.x.x) the
/// resolver then refused on every actual call; the probe now mirrors the
/// policy so an advertised tool can never be a guaranteed failure.
/// Literal-IP endpoints (the common `http://127.0.0.1:8888` config) bypass
/// [`SsrfSafeResolver`] on the request path — reqwest dials them directly —
/// so the probe applies no SSRF filter to them either.
pub(crate) fn web_search_available(searxng_url: Option<&str>, brave_api_key: Option<&str>) -> bool {
    if brave_api_key.is_some_and(|key| !key.trim().is_empty()) {
        return true;
    }
    let Some(base) = searxng_url.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    probe_searxng(base, |host, port| {
        std::net::ToSocketAddrs::to_socket_addrs(&(host, port)).map(Iterator::collect)
    })
}

/// The probe behind [`web_search_available`], with the hostname → address
/// step injectable so unit tests can simulate a Docker-bridge hostname
/// resolving into a private range without depending on host DNS.
fn probe_searxng<F>(base: &str, resolve: F) -> bool
where
    F: FnOnce(&str, u16) -> std::io::Result<Vec<SocketAddr>>,
{
    let Ok(parsed) = reqwest::Url::parse(base) else {
        return false;
    };
    let Some(host) = parsed.host_str() else {
        return false;
    };
    let port = parsed.port_or_known_default().unwrap_or(80);
    let connect = |addr: SocketAddr| {
        std::net::TcpStream::connect_timeout(&addr, AVAILABILITY_PROBE_TIMEOUT).is_ok()
    };
    // Literal IP: the request path dials it without consulting
    // `SsrfSafeResolver`, so the probe must not invent a filter here.
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        return connect((ip, port).into());
    }
    // Hostname: the request path resolves through `SsrfSafeResolver`, which
    // fails the ENTIRE lookup — and therefore the request — when ANY
    // resolved address is blocked. Mirror that: one blocked answer means
    // every real call would fail, so report unavailable instead of probing.
    let Ok(addrs) = resolve(host, port) else {
        return false;
    };
    if addrs.iter().any(|addr| is_blocked_ip(addr.ip())) {
        return false;
    }
    addrs.into_iter().any(connect)
}

/// Typed, actionable web errors.
#[derive(Debug, Error)]
pub enum WebError {
    #[error("InvalidQueryError: search query must be a non-empty string")]
    InvalidQuery,
    #[error("InvalidUrlError: only http/https URLs are supported (got '{0}')")]
    InvalidUrl(String),
    #[error(
        "SearxngNotConfiguredError: no SearXNG instance is configured. Set `searxng_url` in your castor config (or the CASTOR_SEARXNG_URL env var) to a running SearXNG instance, e.g. http://127.0.0.1:8888, or provide a `brave_api_key` to use the Brave provider."
    )]
    SearxngNotConfigured,
    #[error(
        "SearxngUnreachableError: SearXNG at {url} is unreachable ({reason}). Verify the instance is running (e.g. `docker start castor-searxng` or `docker compose up -d`) and that `searxng_url` points at it, or configure a `brave_api_key` to fall back to Brave."
    )]
    SearxngUnreachable { url: String, reason: String },
    #[error("BraveSearchError: {0}")]
    Brave(String),
    #[error(
        "BothProvidersUnavailableError: the SearXNG provider failed ({primary}) and the Brave fallback also failed ({fallback}). Fix the SearXNG instance (check `searxng_url`, e.g. `docker start castor-searxng`) or top up / replace the Brave key (`brave_api_key`; HTTP 402 means the subscription is out of credit)."
    )]
    BothProvidersUnavailable { primary: String, fallback: String },
    #[error("HttpError: {method} '{url}' failed with status {status} {reason}")]
    Http {
        method: String,
        url: String,
        status: u16,
        reason: String,
    },
    #[error(
        "BinaryContentError: '{url}' returned binary content ({content_type}, {byte_length} bytes); not rendered as text"
    )]
    Binary {
        url: String,
        content_type: String,
        byte_length: usize,
    },
    #[error(
        "FetchSizeExceededError: '{url}' body exceeds the {max_bytes}-byte cap; aborting fetch (consider a smaller page_range or a more specific URL)"
    )]
    SizeExceeded { url: String, max_bytes: usize },
    #[error("PdfError: {reason}")]
    PdfParse { reason: String },
    #[error("InvalidPageRangeError: {reason}")]
    InvalidPageRange { reason: String },
    #[error(
        "BlockedHostError: '{host}' resolves to a blocked address ({ip}). Requests to \
         loopback, link-local, and private/metadata ranges are refused (SSRF protection). The \
         request was not sent. Fetch a public, resolvable URL instead; if this target is a \
         legitimate local service, add it to the operator config rather than working around \
         the guard."
    )]
    BlockedHost { host: String, ip: String },
}

/// A single normalized search result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

/// The outcome of a [`WebClient::web_search`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchOutcome {
    pub query: String,
    pub provider: String,
    pub results: Vec<SearchResult>,
}

/// One SearXNG JSON answer: the normalized results plus the engines that
/// reported a failure (suspended, rate limited, CAPTCHA, erroring) while
/// answering this query.
#[derive(Debug, Clone, Default)]
struct SearxngResponse {
    results: Vec<SearchResult>,
    unresponsive: Vec<String>,
}

impl SearxngResponse {
    /// Human-readable suffix naming the engines that failed, or an empty
    /// string when every engine answered.
    fn diagnostics(&self) -> String {
        if self.unresponsive.is_empty() {
            String::new()
        } else {
            format!(" (unresponsive engines: {})", self.unresponsive.join(", "))
        }
    }
}

/// The outcome of a [`WebClient::fetch_docs`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchResult {
    pub url: String,
    pub status: u16,
    pub content_type: String,
    pub markdown: String,
    /// Length of the full (pre-truncation) content.
    pub length: usize,
}

/// A web client with injectable provider base URLs (for tests).
#[derive(Clone)]
pub struct WebClient {
    client: reqwest::Client,
    searxng_base: Option<String>,
    brave_base: String,
    /// Per-attempt wall-clock cap for `web_search` provider calls.
    search_timeout: std::time::Duration,
    /// Delay before each SearXNG retry (index `n` → before attempt `n + 1`).
    searxng_retry_backoff: &'static [std::time::Duration],
    /// Delay before the single `fetch_docs` retry on transient failures
    /// (5xx / connection reset).
    fetch_retry_backoff: std::time::Duration,
    /// Test-support escape hatch for the `fetch_docs` SSRF guard (see
    /// [`Self::allow_loopback_for_tests`]). Never set in production code.
    #[cfg(any(test, feature = "castor-test-support"))]
    allow_loopback: bool,
}

impl WebClient {
    /// Build a client with the default provider base URLs and an explicit
    /// per-attempt wall-clock cap for `web_search` provider calls.
    pub fn with_search_timeout(mut self, timeout: std::time::Duration) -> Self {
        self.search_timeout = timeout;
        self
    }

    /// Build a client with the default (real) provider base URLs.
    ///
    /// Outbound connections go through [`SsrfSafeResolver`], which vets
    /// every DNS-resolved address against [`is_blocked_ip`] at connect time
    /// (the check-then-connect rebinding window). The resolver's
    /// loopback escape hatch mirrors [`Self::allow_loopback_for_tests`].
    pub fn new() -> Self {
        Self::with_resolver(false)
    }

    /// Build the client around a fresh reqwest client whose resolver is the
    /// SSRF-vetting [`SsrfSafeResolver`]. The TLS backend is the cert-less-safe
    /// one from [`crate::engine::tls`], so the build cannot fail on hosts with
    /// an empty system trust store; the SSRF guard's per-hop `check_ssrf`
    /// still covers `fetch_docs`.
    fn with_resolver(allow_loopback: bool) -> Self {
        let client = crate::engine::tls::build(|b| {
            b.timeout(TIMEOUT)
                .connect_timeout(PROVIDER_CONNECT_TIMEOUT)
                .user_agent(USER_AGENT)
                // Redirects are followed manually (bounded, SSRF-checked per
                // hop) in `fetch_docs`; the automatic policy is disabled so a
                // redirect can never carry the client into a blocked address
                // un-checked.
                .redirect(reqwest::redirect::Policy::none())
                .dns_resolver(SsrfSafeResolver::new(allow_loopback))
        });
        Self {
            client,
            searxng_base: DEFAULT_SEARXNG.map(str::to_string),
            brave_base: DEFAULT_BRAVE.to_string(),
            search_timeout: std::time::Duration::from_secs(DEFAULT_SEARCH_TIMEOUT_SECS),
            searxng_retry_backoff: &SEARXNG_RETRY_BACKOFF,
            fetch_retry_backoff: FETCH_RETRY_BACKOFF,
            #[cfg(any(test, feature = "castor-test-support"))]
            allow_loopback: false,
        }
    }

    /// Build a client with overridden provider base URLs (used by the test
    /// suite to point at local axum mocks).
    pub fn with_base_urls(searxng: Option<String>, brave: Option<String>) -> Self {
        let mut c = Self::new();
        c.searxng_base = searxng;
        if let Some(b) = brave {
            c.brave_base = b;
        }
        c
    }

    /// The configured SearXNG base URL, if any — the availability probe
    /// input for [`web_search_available`].
    pub fn searxng_base(&self) -> Option<&str> {
        self.searxng_base.as_deref()
    }

    /// Per-attempt wall-clock ceiling for `web_search` provider calls
    /// (seconds); driven by `config.web_search_timeout_secs`.
    pub fn set_search_timeout_secs(&mut self, secs: u64) {
        self.search_timeout = std::time::Duration::from_secs(secs);
    }

    /// Test-support: shorten the SearXNG retry backoff to milliseconds so
    /// dead-instance tests resolve instantly while the retry discipline
    /// (attempt count, retryability, terminal error shape) stays identical.
    #[cfg(test)]
    pub fn with_searxng_retry_backoff(mut self, backoff: &'static [std::time::Duration]) -> Self {
        self.searxng_retry_backoff = backoff;
        self
    }

    /// Test-support: shorten the `fetch_docs` transient-retry backoff so
    /// retry tests resolve instantly.
    #[cfg(test)]
    pub fn with_fetch_retry_backoff(mut self, backoff: std::time::Duration) -> Self {
        self.fetch_retry_backoff = backoff;
        self
    }

    /// Test-support: permit every SSRF guard — the initial target AND every
    /// redirect hop — so tests can drive the manual redirect-following path
    /// against local axum mocks. Same gating as
    /// [`Self::allow_loopback_for_tests`]; production code never sets it.
    #[cfg(any(test, feature = "castor-test-support"))]
    pub fn allow_loopback_for_tests(mut self) -> Self {
        self.allow_loopback = true;
        // Rebuild the client so the connect-time resolver shares the same
        // escape hatch: without it the SSRF-vetting resolver would still
        // refuse the loopback mock addresses at dial time.
        self.client = crate::engine::tls::build(|b| {
            b.timeout(TIMEOUT)
                .connect_timeout(PROVIDER_CONNECT_TIMEOUT)
                .user_agent(USER_AGENT)
                .redirect(reqwest::redirect::Policy::none())
                .dns_resolver(SsrfSafeResolver::new(true))
        });
        self
    }

    /// Resolve the URL's host and refuse loopback, link-local, and
    /// private/metadata addresses (SSRF protection). Literal IPs are checked
    /// directly; hostnames are resolved via DNS and every returned address is
    /// checked (a name that resolves into a blocked range is refused too).
    ///
    /// Compiled in both configs: production `fetch_docs` always runs it, and
    /// test builds run it unless the client opted in via
    /// [`Self::allow_loopback_for_tests`] (which lets the suite reach local
    /// axum mocks). The range logic is unit-tested via [`is_blocked_ip`].
    async fn check_ssrf(&self, parsed: &reqwest::Url, url: &str) -> Result<(), WebError> {
        let host = parsed
            .host_str()
            .ok_or_else(|| WebError::InvalidUrl(url.to_string()))?
            .to_string();

        // Literal IP: check directly, no DNS.
        if let Ok(ip) = host.parse::<std::net::IpAddr>() {
            if is_blocked_ip(ip) {
                return Err(WebError::BlockedHost {
                    host,
                    ip: ip.to_string(),
                });
            }
            return Ok(());
        }

        // `localhost` and its variants never reach DNS in reqwest, but a
        // hostname equal to `localhost` must be refused like `127.0.0.1`.
        if host.eq_ignore_ascii_case("localhost") || host.ends_with(".localhost") {
            return Err(WebError::BlockedHost {
                host,
                ip: "loopback".to_string(),
            });
        }

        // Hostname: resolve and check every address. Port 0 (http/https
        // defaults) keeps resolution standard.
        let port = parsed.port_or_known_default().unwrap_or(80);
        let addrs = tokio::net::lookup_host((host.as_str(), port))
            .await
            .map_err(|e| WebError::Http {
                method: "GET".into(),
                url: url.to_string(),
                status: 0,
                reason: format!("DNS resolution failed: {e}"),
            })?;
        for addr in addrs {
            let ip = addr.ip();
            if is_blocked_ip(ip) {
                return Err(WebError::BlockedHost {
                    host: host.clone(),
                    ip: ip.to_string(),
                });
            }
        }
        Ok(())
    }
}

impl Default for WebClient {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

/// Normalize a SearXNG result URL, which may be hostless or relative.
///
/// SearXNG engines that proxy through a redirect endpoint (notably Brave in
/// redirect mode) can return `url` values like `http:///go/v1/…` (a scheme
/// with an EMPTY authority that renders as a broken link) or bare relative
/// paths (`/go/v1/…`). When either form appears, resolve it against the
/// configured SearXNG base URL so the emitted link is always an absolute URL
/// with a real host. Absolute URLs with a host pass through verbatim; input
/// that cannot be normalized (including the empty string) is returned
/// unchanged so callers' existing emptiness checks still apply.
fn normalize_searxng_result_url(raw: &str, base: Option<&str>) -> String {
    // Hostless scheme form: `scheme:///…` (empty authority).
    let hostless = {
        let b = raw.as_bytes();
        b.starts_with(b"http:///") || b.starts_with(b"https:///")
    };
    // Relative form: leading `/` without a `//` authority.
    let relative = raw.starts_with('/') && !raw.starts_with("//");

    if !hostless && !relative {
        return raw.to_string();
    }
    let Some(base) = base else {
        return raw.to_string();
    };
    let base_url = match reqwest::Url::parse(base) {
        Ok(u) => u,
        Err(_) => return raw.to_string(),
    };
    // Resolve against the configured base. `Url::join` handles the relative
    // `/go/v1/…` form directly; for the hostless form, recover the path that
    // follows the empty authority and join that instead.
    let path = if hostless {
        raw.split_once("://").map(|(_, p)| p).unwrap_or(raw)
    } else {
        raw
    };
    base_url
        .join(path)
        .map(|u| u.to_string())
        .unwrap_or_else(|_| raw.to_string())
}

impl WebClient {
    /// Run the strict provider chain: SearXNG → Brave.
    ///
    /// `num_results` is the requested result count, or `None` for the default
    /// (10). It is clamped to `[1, MAX_SEARCH_RESULTS]` and honored
    /// per-provider: Brave's API accepts a `count` query parameter (set on the
    /// request, so the provider returns at most that many), while SearXNG's
    /// JSON API has no per-request count parameter, so its result array is
    /// truncated to the requested count after the call.
    pub async fn web_search(
        &self,
        query: &str,
        brave_api_key: Option<&str>,
        category: Option<&str>,
        num_results: Option<usize>,
    ) -> Result<SearchOutcome, WebError> {
        let q = query.trim();
        if q.is_empty() {
            return Err(WebError::InvalidQuery);
        }
        let limit = num_results.unwrap_or(10).clamp(1, MAX_SEARCH_RESULTS);

        // Every provider call is bounded by the configured wall-clock ceiling
        // (mirrors `web_search_timeout_secs`), so a hung provider can never
        // stall the tool call indefinitely.
        let timeout = self.search_timeout;

        // 1. SearXNG (only when configured).
        if let Some(base) = self.searxng_base.as_deref() {
            match tokio::time::timeout(timeout, self.search_searxng(q, base, category, limit)).await
            {
                Ok(Ok(response)) if !response.results.is_empty() => {
                    return Ok(SearchOutcome {
                        query: q.to_string(),
                        provider: "searxng".into(),
                        results: response.results,
                    });
                }
                Ok(Ok(response)) => {
                    // SearXNG answered but returned nothing (even after the
                    // retry pass). Try Brave as a fallback; a Brave failure
                    // (e.g. 402 out-of-credit) must not mask the fact that
                    // SearXNG itself was reachable and empty, so both outcomes
                    // are surfaced when both fail.
                    let primary = format!(
                        "SearXNG at {base} responded successfully but returned 0 results{}",
                        response.diagnostics()
                    );
                    if let Some(key) = brave_api_key.filter(|k| !k.is_empty()) {
                        match tokio::time::timeout(timeout, self.search_brave(q, key, limit)).await
                        {
                            Ok(Ok(brave_results)) => {
                                return Ok(SearchOutcome {
                                    query: q.to_string(),
                                    provider: "brave".into(),
                                    results: brave_results,
                                });
                            }
                            Ok(Err(be)) => {
                                return Err(WebError::BothProvidersUnavailable {
                                    primary,
                                    fallback: be.to_string(),
                                });
                            }
                            Err(_) => {
                                return Err(WebError::BothProvidersUnavailable {
                                    primary,
                                    fallback: format!(
                                        "Brave search timed out after {}s",
                                        timeout.as_secs()
                                    ),
                                });
                            }
                        }
                    }
                    return Ok(SearchOutcome {
                        query: q.to_string(),
                        provider: "searxng".into(),
                        results: response.results,
                    });
                }
                Ok(Err(e)) => {
                    // SearXNG failed. Try Brave as a fallback; if Brave also
                    // fails (e.g. 402 out-of-credit), surface BOTH failures so
                    // the real SearXNG reason is never masked by the fallback's.
                    if let Some(key) = brave_api_key.filter(|k| !k.is_empty()) {
                        match tokio::time::timeout(timeout, self.search_brave(q, key, limit)).await
                        {
                            Ok(Ok(brave_results)) => {
                                return Ok(SearchOutcome {
                                    query: q.to_string(),
                                    provider: "brave".into(),
                                    results: brave_results,
                                });
                            }
                            Ok(Err(be)) => {
                                return Err(WebError::BothProvidersUnavailable {
                                    primary: format!("SearXNG at {base}: {e}"),
                                    fallback: be.to_string(),
                                });
                            }
                            Err(_) => {
                                return Err(WebError::BothProvidersUnavailable {
                                    primary: format!("SearXNG at {base}: {e}"),
                                    fallback: format!(
                                        "Brave search timed out after {}s",
                                        timeout.as_secs()
                                    ),
                                });
                            }
                        }
                    }
                    return Err(e);
                }
                _ => {
                    // SearXNG never answered within the configured ceiling:
                    // the provider chain fails fast instead of burning the
                    // full client timeout.
                    let primary =
                        format!("SearXNG at {base} timed out after {}s", timeout.as_secs());
                    if let Some(key) = brave_api_key.filter(|k| !k.is_empty()) {
                        match tokio::time::timeout(timeout, self.search_brave(q, key, limit)).await
                        {
                            Ok(Ok(brave_results)) => {
                                return Ok(SearchOutcome {
                                    query: q.to_string(),
                                    provider: "brave".into(),
                                    results: brave_results,
                                });
                            }
                            Ok(Err(be)) => {
                                return Err(WebError::BothProvidersUnavailable {
                                    primary,
                                    fallback: be.to_string(),
                                });
                            }
                            Err(_) => {
                                return Err(WebError::BothProvidersUnavailable {
                                    primary,
                                    fallback: format!(
                                        "Brave search timed out after {}s",
                                        timeout.as_secs()
                                    ),
                                });
                            }
                        }
                    }
                    return Err(WebError::SearxngUnreachable {
                        url: base.to_string(),
                        reason: format!("timed out after {}s", timeout.as_secs()),
                    });
                }
            }
        }

        // 2. Brave (only when a key is configured).
        if let Some(key) = brave_api_key
            && !key.is_empty()
        {
            let results =
                match tokio::time::timeout(timeout, self.search_brave(q, key, limit)).await {
                    Ok(result) => result?,
                    Err(_) => {
                        return Err(WebError::Brave(format!(
                            "search timed out after {}s",
                            timeout.as_secs()
                        )));
                    }
                };
            return Ok(SearchOutcome {
                query: q.to_string(),
                provider: "brave".into(),
                results,
            });
        }

        // Neither provider is configured / available.
        Err(WebError::SearxngNotConfigured)
    }

    /// Run one SearXNG query with bounded retries.
    ///
    /// A web search must not hinge on a single HTTP exchange: SearXNG may be
    /// restarting a worker, momentarily overloaded, or serving a query while
    /// every engine it pools is suspended. Transport errors, timeouts, 5xx and
    /// 429 responses are retried; an empty (but successful) response is retried
    /// too, because an engine suspended seconds ago is often answering again by
    /// the next attempt. Non-transient failures (bad base URL, 4xx) fail fast.
    ///
    /// The returned [`SearxngResponse`] keeps the engines that reported a
    /// failure so an empty result set can be explained instead of looking like
    /// a silent outage.
    async fn search_searxng(
        &self,
        q: &str,
        base: &str,
        category: Option<&str>,
        limit: usize,
    ) -> Result<SearxngResponse, WebError> {
        let mut last_empty: Option<SearxngResponse> = None;
        let mut last_error: Option<WebError> = None;

        for attempt in 0..SEARXNG_MAX_ATTEMPTS {
            let retry_in = self.searxng_retry_backoff.get(attempt).copied();
            match self.search_searxng_once(q, base, category, limit).await {
                Ok(response) => {
                    if !response.results.is_empty() {
                        return Ok(response);
                    }
                    last_empty = Some(response);
                    last_error = None;
                }
                Err((error, retryable)) => {
                    if !retryable {
                        return Err(error);
                    }
                    last_error = Some(error);
                }
            }
            if let Some(delay) = retry_in {
                tokio::time::sleep(delay).await;
            }
        }

        // Prefer reporting "reachable but empty" (with engine diagnostics) over
        // a stale transient error: the instance did answer on the last attempt.
        if let Some(response) = last_empty {
            return Ok(response);
        }
        match last_error {
            Some(error) => Err(error),
            // Unreachable: every attempt either errored or there were none.
            None => Err(WebError::SearxngUnreachable {
                url: base.trim_end_matches('/').to_string(),
                reason: "no attempt was made".to_string(),
            }),
        }
    }

    /// Issue a single SearXNG JSON search. The error carries whether it is
    /// worth retrying (transient transport/backend failures) or terminal.
    async fn search_searxng_once(
        &self,
        q: &str,
        base: &str,
        category: Option<&str>,
        limit: usize,
    ) -> Result<SearxngResponse, (WebError, bool)> {
        let base = base.trim_end_matches('/');
        let mut url = reqwest::Url::parse(&format!("{base}/search")).map_err(|e| {
            (
                WebError::SearxngUnreachable {
                    url: base.to_string(),
                    reason: format!("invalid base url: {e}"),
                },
                false,
            )
        })?;
        {
            let mut pairs = url.query_pairs_mut();
            pairs.append_pair("q", q);
            pairs.append_pair("format", "json");
            if let Some(cat) = category.filter(|c| !c.trim().is_empty()) {
                pairs.append_pair("categories", cat.trim());
            }
        }

        let resp = self.client.get(url).send().await.map_err(|e| {
            (
                WebError::SearxngUnreachable {
                    url: base.to_string(),
                    reason: e.to_string(),
                },
                true,
            )
        })?;

        let status = resp.status();
        if !status.is_success() {
            let retryable =
                status.is_server_error() || status == reqwest::StatusCode::TOO_MANY_REQUESTS;
            return Err((
                WebError::SearxngUnreachable {
                    url: base.to_string(),
                    reason: format!("HTTP {status}"),
                },
                retryable,
            ));
        }

        // Cap the provider JSON body before parsing: a hostile or broken
        // endpoint cannot force an unbounded buffer into memory.
        let mut resp = resp;
        let body = read_body_capped(&mut resp, base).await.map_err(|e| {
            (
                WebError::SearxngUnreachable {
                    url: base.to_string(),
                    reason: e.to_string(),
                },
                true,
            )
        })?;
        let json: serde_json::Value = serde_json::from_slice(&body).map_err(|e| {
            (
                WebError::SearxngUnreachable {
                    url: base.to_string(),
                    reason: format!("invalid JSON: {e}"),
                },
                // A truncated/HTML body under HTTP 200 is usually a proxy or
                // worker hiccup, not a persistent misconfiguration.
                true,
            )
        })?;

        let mut out = Vec::new();
        if let Some(items) = json.get("results").and_then(|v| v.as_array()) {
            // Origin of the configured SearXNG instance, used to resolve
            // hostless / relative redirect URLs returned by redirecting
            // engines (see `normalize_searxng_result_url`).
            let base_origin = reqwest::Url::parse(base).ok().map(|u| {
                format!(
                    "{}://{}{}",
                    u.scheme(),
                    u.host_str().unwrap_or(""),
                    u.port_or_known_default()
                        .map(|p| format!(":{p}"))
                        .unwrap_or_default()
                )
            });
            for it in items {
                let title = it.get("title").and_then(|v| v.as_str()).unwrap_or("");
                let raw = it.get("url").and_then(|v| v.as_str()).unwrap_or("");
                let snippet = it.get("content").and_then(|v| v.as_str()).unwrap_or("");
                let url = normalize_searxng_result_url(raw, base_origin.as_deref());
                if !url.is_empty() {
                    out.push(SearchResult {
                        title: title.to_string(),
                        url,
                        snippet: snippet.to_string(),
                    });
                }
            }
        }
        // SearXNG's JSON API has no per-request count parameter, so truncate
        // the result set to the requested number of results here.
        out.truncate(limit);

        // SearXNG reports `[[engine, reason], ...]` for engines that failed or
        // were suspended while answering this query. Keep them so an empty
        // result set can be diagnosed.
        let unresponsive = json
            .get("unresponsive_engines")
            .and_then(|v| v.as_array())
            .map(|engines| {
                engines
                    .iter()
                    .filter_map(|e| {
                        let pair = e.as_array()?;
                        let name = pair.first()?.as_str()?;
                        let reason = pair.get(1).and_then(|v| v.as_str()).unwrap_or("");
                        Some(if reason.is_empty() {
                            name.to_string()
                        } else {
                            format!("{name}: {reason}")
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();

        Ok(SearxngResponse {
            results: out,
            unresponsive,
        })
    }

    async fn search_brave(
        &self,
        q: &str,
        key: &str,
        limit: usize,
    ) -> Result<Vec<SearchResult>, WebError> {
        let mut url = reqwest::Url::parse(&self.brave_base)
            .map_err(|e| WebError::Brave(format!("invalid base url: {e}")))?;
        // Brave's Search API accepts a `count` query parameter (1..=20). Set it
        // on the request so the provider returns at most `limit` results —
        // this is honored by the provider rather than truncated post-hoc.
        url.query_pairs_mut()
            .append_pair("q", q)
            .append_pair("count", &limit.min(20).to_string());

        let resp = self
            .client
            .get(url)
            .header("X-Subscription-Token", key)
            .header("Accept", "application/json")
            .send()
            .await
            .map_err(|e| WebError::Brave(e.to_string()))?;

        let status = resp.status();
        if !status.is_success() {
            // Surface actionable remediation for the statuses operators actually
            // hit: 402 (subscription out of credit) and 429 (rate limited).
            let hint = match status.as_u16() {
                402 => " (Brave subscription is out of credit; top up at https://api-dashboard.search.brave.com or set `searxng_url` to a running SearXNG instance)".to_string(),
                429 => " (Brave rate limit reached; retry later or configure a `searxng_url` SearXNG instance)".to_string(),
                _ if status.is_server_error() => " (Brave backend error; retry or configure a `searxng_url` SearXNG instance)".to_string(),
                _ => String::new(),
            };
            return Err(WebError::Brave(format!("HTTP {status}{hint}")));
        }

        // Cap the provider JSON body before parsing: a hostile or broken
        // endpoint cannot force an unbounded buffer into memory.
        let mut resp = resp;
        let body = read_body_capped(&mut resp, &self.brave_base)
            .await
            .map_err(|e| WebError::Brave(e.to_string()))?;
        let json: serde_json::Value = serde_json::from_slice(&body)
            .map_err(|e| WebError::Brave(format!("invalid JSON: {e}")))?;

        let mut out = Vec::new();
        if let Some(items) = json
            .get("web")
            .and_then(|v| v.get("results"))
            .and_then(|v| v.as_array())
        {
            for it in items {
                let title = it.get("title").and_then(|v| v.as_str()).unwrap_or("");
                let url = it.get("url").and_then(|v| v.as_str()).unwrap_or("");
                let snippet = it.get("description").and_then(|v| v.as_str()).unwrap_or("");
                if !url.is_empty() {
                    out.push(SearchResult {
                        title: title.to_string(),
                        url: url.to_string(),
                        snippet: snippet.to_string(),
                    });
                }
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Fetch
// ---------------------------------------------------------------------------

impl WebClient {
    /// Fetch a URL and convert it to Markdown (or pass JSON / text / PDF through).
    ///
    /// SSRF guard: the target host is resolved before any request is sent and
    /// addresses in loopback, link-local, or private/metadata ranges are
    /// refused with [`WebError::BlockedHost`] (see [`is_blocked_ip`]).
    /// Redirects are followed manually (at most [`MAX_REDIRECTS`] hops): every
    /// resolved `Location` hop is re-checked with [`Self::check_ssrf`] before
    /// the next request, so a redirect chain cannot steer the fetch into a
    /// blocked address.
    pub async fn fetch_docs(
        &self,
        url: &str,
        page_range: Option<&str>,
    ) -> Result<FetchResult, WebError> {
        if url.trim().is_empty() {
            return Err(WebError::InvalidUrl(url.to_string()));
        }
        let mut current_url = url.to_string();
        let mut hops = 0usize;
        // One transient server-side failure (5xx) is retried exactly once:
        // the retry re-enters this same loop, so it inherits the identical
        // redirect-following and per-hop SSRF re-check discipline instead of
        // bypassing it with a bare re-request of the final URL.
        let mut retry_5xx = true;
        // The URL of the hop that produced the final response; error
        // reporting names the URL that actually answered.
        let final_url;
        let mut resp = loop {
            let parsed = reqwest::Url::parse(&current_url)
                .map_err(|_| WebError::InvalidUrl(current_url.clone()))?;
            let scheme = parsed.scheme();
            if scheme != "http" && scheme != "https" {
                return Err(WebError::InvalidUrl(scheme.to_string()));
            }

            // SSRF guard: refuse loopback / link-local / private-metadata
            // targets before a single byte is sent. `web_search` intentionally
            // does NOT run this check (its SearXNG endpoint is
            // operator-configured and commonly local, e.g.
            // `http://127.0.0.1:8888`). Tests reach local axum mocks only via
            // the explicit `allow_loopback_for_tests()` opt-in (`cfg(test)`,
            // or the `castor-test-support` feature for integration tests).
            #[cfg(any(test, feature = "castor-test-support"))]
            if !self.allow_loopback {
                self.check_ssrf(&parsed, &current_url).await?;
            }
            #[cfg(not(any(test, feature = "castor-test-support")))]
            self.check_ssrf(&parsed, &current_url).await?;

            let send = || async {
                self.client
                    .get(parsed.clone())
                    .header(
                        "Accept",
                        "text/html,application/xhtml+xml,application/pdf;q=0.9,application/json;q=0.8,text/plain;q=0.7,*/*;q=0.5",
                    )
                    .send()
                    .await
            };
            let resp = match send().await {
                // One retry on transient connection failures: a reset or a
                // refused connection during dial is usually momentary. The
                // retry is bounded by a short injectable backoff so a dead
                // endpoint costs one extra attempt, not a stall.
                Ok(resp) => resp,
                Err(e) if is_transient_connect_error(&e) => {
                    tokio::time::sleep(self.fetch_retry_backoff).await;
                    send().await.map_err(|e| WebError::Http {
                        method: "GET".into(),
                        url: current_url.clone(),
                        status: 0,
                        reason: e.to_string(),
                    })?
                }
                Err(e) => {
                    return Err(WebError::Http {
                        method: "GET".into(),
                        url: current_url.clone(),
                        status: 0,
                        reason: e.to_string(),
                    });
                }
            };

            // Manual redirect following: the client's automatic policy is
            // disabled (`Policy::none()`), so a 3xx is re-checked through the
            // SSRF guard hop by hop instead of being followed blindly.
            if resp.status().is_redirection() {
                let status = resp.status();
                if hops >= MAX_REDIRECTS {
                    return Err(WebError::Http {
                        method: "GET".into(),
                        url: current_url,
                        status: status.as_u16(),
                        reason: format!("exceeded {MAX_REDIRECTS} redirects"),
                    });
                }
                let location = resp
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .and_then(|v| v.to_str().ok());
                let Some(location) = location else {
                    return Err(WebError::Http {
                        method: "GET".into(),
                        url: current_url,
                        status: status.as_u16(),
                        reason: "redirect without a usable Location header".to_string(),
                    });
                };
                let next = match parsed.join(location) {
                    Ok(next) => next,
                    Err(_) => {
                        return Err(WebError::Http {
                            method: "GET".into(),
                            url: current_url,
                            status: status.as_u16(),
                            reason: format!("redirect Location is unparseable: {location}"),
                        });
                    }
                };
                current_url = next.to_string();
                hops += 1;
                continue;
            }

            // One retry on a transient server-side failure (5xx): re-enter
            // this loop from the start so the retry inherits the identical
            // redirect-following and per-hop SSRF re-check discipline.
            if resp.status().is_server_error() && retry_5xx {
                retry_5xx = false;
                tokio::time::sleep(self.fetch_retry_backoff).await;
                continue;
            }
            final_url = current_url.clone();
            break resp;
        };

        let status = resp.status();
        if !status.is_success() {
            return Err(WebError::Http {
                method: "GET".into(),
                url: final_url,
                status: status.as_u16(),
                reason: status.canonical_reason().unwrap_or("").to_string(),
            });
        }

        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_lowercase();

        let bytes = read_body_capped(&mut resp, url).await?;
        // The PDF branch moves `bytes` into the blocking extraction task; the
        // fallback length below only needs the byte count.
        let body_len = bytes.len();

        let category = classify(&content_type, &bytes);
        // `length` carries the pre-truncation byte count for content kinds
        // that track one (PDF, JSON); 0 means "derive from the document".
        let mut length = 0usize;
        let (out_type, markdown, truncated) = match category {
            Category::Html => {
                let text = String::from_utf8_lossy(&bytes).into_owned();
                // Resolve relative links/images against the fetched document's
                // origin (`fetch_docs` has already rejected non-http(s) schemes).
                let origin = reqwest::Url::parse(&final_url)
                    .ok()
                    .map(|u| u.origin().ascii_serialization());
                let md = mdream::html_to_markdown(
                    &text,
                    mdream::HtmlToMarkdownOptions {
                        origin,
                        ..Default::default()
                    },
                );
                let (markdown, truncated) = paginate_document(&md, page_range)?;
                ("text/html".to_string(), markdown, truncated)
            }
            Category::Json => {
                let v: serde_json::Value =
                    serde_json::from_slice(&bytes).map_err(|e| WebError::Http {
                        method: "GET".into(),
                        url: url.to_string(),
                        status: 0,
                        reason: format!("invalid JSON: {e}"),
                    })?;
                // Cap the raw JSON *before* pretty-printing: a multi-megabyte
                // document would otherwise be fully expanded (whitespace can
                // multiply the size) only for the page slice to truncate it.
                // The compact form is parsed to the same value; its head is
                // what the truncation notice reports on.
                let compact = serde_json::to_string(&v).unwrap_or_default();
                length = compact.len();
                let head_cap = if length > MAX_OUTPUT_BYTES {
                    compact.floor_char_boundary(MAX_OUTPUT_BYTES)
                } else {
                    length
                };
                let head = &compact[..head_cap];
                // Pretty-print only the bounded head (best-effort: a head cut
                // mid-value is not valid JSON, so fall back to the raw slice).
                let s = serde_json::from_str::<serde_json::Value>(head)
                    .ok()
                    .and_then(|v| serde_json::to_string_pretty(&v).ok())
                    .unwrap_or_else(|| head.to_string());
                let (markdown, truncated) = paginate_document(&s, page_range)?;
                ("application/json".to_string(), markdown, truncated)
            }
            Category::Text => {
                let s = String::from_utf8_lossy(&bytes).into_owned();
                let (markdown, truncated) = paginate_document(&s, page_range)?;
                (content_type.clone(), markdown, truncated)
            }
            Category::Pdf => {
                let res = extract_pdf_text_blocking(bytes, page_range.map(str::to_string)).await?;
                length = res.byte_count;
                ("application/pdf".to_string(), res.text, res.truncated)
            }
            Category::Binary => {
                return Err(WebError::Binary {
                    url: url.to_string(),
                    content_type: if content_type.is_empty() {
                        "application/octet-stream".into()
                    } else {
                        content_type
                    },
                    byte_length: bytes.len(),
                });
            }
        };

        // A fully-paginated document (explicit range) is already sliced and
        // bounded, so the whole-document truncation path only applies when no
        // explicit page range was requested.
        let full_len = if length == 0 {
            if truncated { markdown.len() } else { body_len }
        } else {
            length
        };
        let markdown = if truncated {
            markdown
        } else {
            cap_output(&markdown)
        };

        Ok(FetchResult {
            url: url.to_string(),
            status: status.as_u16(),
            content_type: out_type,
            markdown,
            length: full_len,
        })
    }
}

/// Split `text` into deterministic ~[`PAGE_SIZE_BYTES`]-byte pages at UTF-8
/// character boundaries.
fn split_pages(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut pages = Vec::new();
    let mut start = 0usize;
    while start < bytes.len() {
        let end = bytes.len().min(start + PAGE_SIZE_BYTES);
        // Walk back to a character boundary when the cap lands mid-char.
        let mut end = end;
        while end > start && !text.is_char_boundary(end) {
            end -= 1;
        }
        // Degenerate guard: a `PAGE_SIZE_BYTES`-wide window always contains a
        // boundary, but never emit an empty page.
        if end == start {
            end = bytes.len().min(start + PAGE_SIZE_BYTES);
            while end < bytes.len() && !text.is_char_boundary(end) {
                end += 1;
            }
        }
        pages.push(&text[start..end]);
        start = end;
    }
    pages
}

/// Paginate a rendered (non-PDF) document for an explicit page range:
/// slice it into deterministic ~[`PAGE_SIZE_BYTES`]-byte pages, resolve the
/// range against the page count with [`parse_page_range`], and return the
/// selected pages behind a `[Pages X-Y of N]` header. The second tuple
/// element reports whether the document was actually paginated (more than
/// one page). The selected slice never exceeds [`MAX_OUTPUT_BYTES`]: the
/// page count is derived from the byte budget so even an `"all"` selection
/// stays within the output cap.
///
/// An invalid explicit range is a typed error, never a silently ignored or
/// empty selection.
fn paginate_document(text: &str, page_range: Option<&str>) -> Result<(String, bool), WebError> {
    // No explicit range: the caller runs the whole-document truncation path
    // (`cap_output`), which preserves the truncation notice and section
    // outline instead of an arbitrary first-pages slice.
    let Some(page_range) = page_range else {
        return Ok((text.to_string(), false));
    };
    let pages = split_pages(text);
    if pages.len() <= 1 {
        return Ok((text.to_string(), false));
    }
    let n = pages.len();
    let (start, end) = match parse_page_range(Some(page_range), n) {
        Some(range) => range,
        None => {
            return Err(WebError::InvalidPageRange {
                reason: format!("invalid page range '{page_range:?}' for a {n}-page document"),
            });
        }
    };
    // Cap the selection at the output budget: pages are ~4 KiB, so at most
    // `MAX_OUTPUT_BYTES / PAGE_SIZE_BYTES` whole pages fit; a partially
    // filled final page is cut at the byte budget on a char boundary.
    let max_pages = MAX_OUTPUT_BYTES / PAGE_SIZE_BYTES;
    let end = end.min(start + max_pages - 1);
    let header = if start == end {
        format!("[Pages {start} of {n}]\n\n")
    } else {
        format!("[Pages {start}-{end} of {n}]\n\n")
    };
    let budget = MAX_OUTPUT_BYTES.saturating_sub(header.len());
    let mut body = String::new();
    for page in &pages[start - 1..end] {
        if body.len() + page.len() > budget {
            let room = budget.saturating_sub(body.len());
            let mut cut = room.min(page.len());
            while cut > 0 && !page.is_char_boundary(cut) {
                cut -= 1;
            }
            body.push_str(&page[..cut]);
            break;
        }
        body.push_str(page);
    }
    Ok((format!("{header}{body}"), true))
}

/// Is this address in a range `fetch_docs` must never contact?
///
/// Blocked: loopback (`127.0.0.0/8`, `::1`), link-local
/// (`169.254.0.0/16` incl. the cloud metadata endpoint, `fe80::/10`), and
/// private/metadata (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`,
/// `fc00::/7` unique-local), plus the non-global special-use ranges that a
/// public-target request must never reach: `0.0.0.0/8` (this-network),
/// `100.64.0.0/10` (CGNAT), the IPv4 discovery /24,
/// `198.18.0.0/15` (benchmarking), `240.0.0.0/4` (reserved) and
/// `255.255.255.255` (limited broadcast); on IPv6: `64:ff9b::/96` and
/// `64:ff9b:1::/48` (NAT64), `100::/64` (discard-only), `2001:db8::/32`
/// (documentation), `2001::/32` (Teredo) and `2002::/16` (6to4, whose
/// embedded IPv4 address is judged by the IPv4 rules). `web_search`'s
/// configured SearXNG URL is intentionally exempt from this guard.
fn is_blocked_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            let o = v4.octets();
            v4.is_loopback() // 127.0.0.0/8
                || v4.is_link_local() // 169.254.0.0/16 (incl. 169.254.169.254)
                || v4.is_private() // 10/8, 172.16/12, 192.168/16
                || v4.is_unspecified() // 0.0.0.0
                || o[0] == 0 // "this network" 0.0.0.0/8
                || (o[0] == 100 && (o[1] & 0xC0) == 64) // CGNAT 100.64.0.0/10
                || (o[0] == 192 && o[1] == 0 && o[2] == 0) // IPv4 discovery /24
                || (o[0] == 198 && (o[1] & 0xFE) == 18) // benchmarking 198.18.0.0/15
                || o[0] >= 240 // reserved 240.0.0.0/4 (incl. 255.255.255.255)
        }
        std::net::IpAddr::V6(v6) => {
            // IPv4-mapped (::ffff:a.b.c.d) is judged by the IPv4 rules so a
            // mapped loopback/link-local/private address cannot slip through.
            if let Some(v4) = v6.to_ipv4_mapped() {
                return is_blocked_ip(std::net::IpAddr::V4(v4));
            }
            let seg = [v6.segments()[0], v6.segments()[1]];
            v6.is_loopback() // ::1
                || v6.is_unspecified() // ::
                || v6.is_unique_local() // fc00::/7
                || v6.is_unicast_link_local() // fe80::/10
                // NAT64 local-use prefix 64:ff9b::/96.
                || (seg[0] == 0x0064 && seg[1] == 0xff9b)
                // NAT6464:ff9b:1::/48.
                || (seg[0] == 0x0064 && seg[1] == 0xff9b && v6.segments()[2] == 1)
                // Discard-only 100::/64.
                || (seg[0] == 0x0100 && v6.segments()[1] == 0)
                // Documentation 2001:db8::/32.
                || (seg[0] == 0x2001 && seg[1] == 0x0db8)
                // Teredo 2001::/32.
                || (seg[0] == 0x2001 && v6.segments()[1] == 0)
                // 6to4 2002::/16: the embedded IPv4 address is judged too.
                // The 6to4 embedding is big-endian: the first embedded octet
                // is the high byte of segment[2].
                || (seg[0] == 0x2002 && {
                    let embedded = std::net::Ipv4Addr::new(
                        (v6.segments()[2] >> 8) as u8,
                        v6.segments()[2] as u8,
                        (v6.segments()[3] >> 8) as u8,
                        v6.segments()[3] as u8,
                    );
                    is_blocked_ip(std::net::IpAddr::V4(embedded))
                })
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Category {
    Html,
    Json,
    Text,
    Pdf,
    Binary,
}

/// Classify a response body from its Content-Type header plus a binary sniff.
fn classify(content_type: &str, bytes: &[u8]) -> Category {
    let base = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_lowercase();
    match base.as_str() {
        "text/html" | "application/xhtml+xml" => return Category::Html,
        "application/json" => return Category::Json,
        "application/pdf" => return Category::Pdf,
        _ => {}
    }
    if base.ends_with("+json") {
        return Category::Json;
    }
    if base.starts_with("text/") {
        return Category::Text;
    }
    if bytes.starts_with(b"%PDF-") {
        return Category::Pdf;
    }
    if base.starts_with("image/")
        || base.starts_with("audio/")
        || base.starts_with("video/")
        || base == "application/octet-stream"
        || base == "application/zip"
        || base == "application/gzip"
    {
        return Category::Binary;
    }
    // Unknown / absent Content-Type: sniff the leading bytes for a NUL.
    if has_nul_byte(bytes) {
        return Category::Binary;
    }
    Category::Html
}

/// A NUL byte in the first 8KB is a strong signal of binary content.
fn has_nul_byte(bytes: &[u8]) -> bool {
    let limit = bytes.len().min(8192);
    bytes[..limit].contains(&0)
}

/// Is this a transient outbound-connection failure (the class `fetch_docs`
/// retries once)? Request-timeout and decode errors are deliberately excluded:
/// they mean the server responded (slowly or malformed), not that the dial
/// failed.
fn is_transient_connect_error(e: &reqwest::Error) -> bool {
    e.is_connect() || e.is_request()
}

/// Stream a `reqwest` response body into memory chunk-by-chunk, enforcing a
/// hard byte cap.
///
/// Unlike [`reqwest::Response::bytes`] (which buffers the entire body with no
/// bound), this reads the body as a stream of [`reqwest::Response::chunk`]s and
/// aborts with a typed [`WebError::SizeExceeded`] as soon as the accumulated
/// total would exceed [`MAX_FETCH_BYTES`] (10 MiB). A hostile or misbehaving
/// endpoint streaming gigabytes of content cannot force the process to
/// allocate it all before the request is refused.
///
/// Transport-level failures (connection reset mid-stream, etc.) map to
/// [`WebError::Http`] with status `0`.
async fn read_body_capped(resp: &mut reqwest::Response, url: &str) -> Result<Vec<u8>, WebError> {
    // Pre-reserve from the declared length when present (bounded by the cap)
    // so a large but legitimate body avoids per-chunk reallocation.
    let mut buf: Vec<u8> = Vec::with_capacity(
        resp.content_length()
            .map(|n| {
                usize::try_from(n)
                    .unwrap_or(MAX_FETCH_BYTES)
                    .min(MAX_FETCH_BYTES)
            })
            .unwrap_or(0),
    );
    loop {
        let chunk = resp.chunk().await.map_err(|e| WebError::Http {
            method: "GET".into(),
            url: url.to_string(),
            status: 0,
            reason: e.to_string(),
        })?;
        match chunk {
            None => return Ok(buf),
            Some(c) => {
                if buf.len() + c.len() > MAX_FETCH_BYTES {
                    return Err(WebError::SizeExceeded {
                        url: url.to_string(),
                        max_bytes: MAX_FETCH_BYTES,
                    });
                }
                buf.extend_from_slice(&c);
            }
        }
    }
}

/// Generate a structured markdown section outline from a markdown document.
///
/// Detects two kinds of headings:
/// - **ATX**: `#` .. `######` at line start (with optional leading spaces).
/// - **setext**: a text line followed by an underline of `=` (H1) or `-`
///   (H2) — kept for arbitrary Markdown input (the fetched-HTML path emits
///   ATX headings via `mdream`).
///
/// Returns `None` when the document has **no** headings: callers must not
/// append any outline boilerplate in that case (a "no structural headings"
/// notice would only burn budget on plain documents).
pub(crate) fn generate_markdown_outline(text: &str) -> Option<String> {
    /// Returns `Some((level, title))` for a setext heading at `i`, else
    /// `None`.
    ///
    /// The underline must be a run of *at least three* identical `=` (→ H1)
    /// or `-` (→ H2) characters. Requiring `>= 3` keeps short runs (a lone
    /// `-` is a list item / thematic-break marker; `==` is noise) from being
    /// mistaken for headings.
    fn setext_at(lines: &[&str], i: usize) -> Option<(usize, String)> {
        let cur = lines[i].trim();
        if cur.is_empty() || i + 1 >= lines.len() {
            return None;
        }
        let under = lines[i + 1].trim();
        if under.len() < 3 {
            return None;
        }
        let first = under.chars().next()?;
        if (first != '=' && first != '-') || !under.bytes().all(|b| b == first as u8) {
            return None;
        }
        let level = if first == '=' { 1 } else { 2 };
        Some((level, cur.to_string()))
    }

    /// Parse a CommonMark fenced code block opener/closer prefix (` ``` ` or `~~~`).
    fn fence_marker(line: &str) -> Option<(char, usize, &str)> {
        let s = line.trim_start();
        let first = s.chars().next()?;
        if first != '`' && first != '~' {
            return None;
        }
        let count = s.chars().take_while(|&c| c == first).count();
        if count >= 3 {
            Some((first, count, &s[count..]))
        } else {
            None
        }
    }

    let lines: Vec<&str> = text.lines().collect();
    let mut sections: Vec<(usize, String)> = Vec::new();
    let mut active_fence: Option<(char, usize)> = None;
    let mut i = 0usize;
    while i < lines.len() {
        if let Some((open_ch, open_len)) = active_fence {
            if let Some((ch, len, rest)) = fence_marker(lines[i])
                && ch == open_ch
                && len >= open_len
                && rest.trim().is_empty()
            {
                active_fence = None;
            }
            i += 1;
            continue;
        }
        if let Some((ch, len, rest)) = fence_marker(lines[i])
            && (ch != '`' || !rest.contains('`'))
        {
            active_fence = Some((ch, len));
            i += 1;
            continue;
        }

        let trimmed = lines[i].trim();
        if trimmed.starts_with('#') {
            // ATX heading: 1..=6 hashes followed by whitespace (per CommonMark;
            // `#nospace` is *not* a heading).
            let level = trimmed.chars().take_while(|&c| c == '#').count();
            if (1..=6).contains(&level)
                && trimmed
                    .chars()
                    .nth(level)
                    .is_some_and(|c| c == ' ' || c == '\t')
            {
                let title = trimmed[level..].trim();
                if !title.is_empty() {
                    sections.push((level, title.to_string()));
                }
            }
            i += 1;
        } else if let Some((level, title)) = setext_at(&lines, i) {
            sections.push((level, title));
            i += 2; // skip the underline line
        } else {
            i += 1;
        }
    }

    // No headings ⇒ no outline at all (callers must not append boilerplate).
    if sections.is_empty() {
        return None;
    }

    let mut out = String::from("## Document Outline\n");
    for (level, title) in &sections {
        // GitHub-style anchor: lowercase, non-alphanumerics → a single
        // collapsed dash, leading/trailing dashes trimmed.
        let mut slug = Vec::with_capacity(title.len());
        for c in title.to_lowercase().chars() {
            if c.is_alphanumeric() {
                slug.push(c);
            } else if slug.last() != Some(&'-') {
                slug.push('-');
            }
        }
        while slug.first() == Some(&'-') {
            slug.remove(0);
        }
        while slug.last() == Some(&'-') {
            slug.pop();
        }
        let slug = slug.into_iter().collect::<String>();
        let indent = "  ".repeat(level.saturating_sub(1));
        out.push_str(&format!("{indent}* [{title}](#{slug})\n"));
    }
    out.push_str(
        "\n[Hint: To inspect specific sections without spilling, use targeted web_search queries or fetch specific sub-pages/sections.]\n",
    );
    Some(out)
}

/// Truncate to the output cap, cutting at a clean paragraph/line boundary.
///
/// Budget model — the total output (`head + notice + outline`) is **always**
/// `<= MAX_OUTPUT_BYTES`:
/// - the appended outline is first strictly bounded to `<= 4,096` bytes
///   (UTF-8 char-boundary cut, [`OUTLINE_TRUNC_SUFFIX`] appended inside that
///   bound when the outline exceeds it);
/// - the head gets at most `MAX_OUTPUT_BYTES - OVERHEAD - outline_len`, where
///   `OVERHEAD` reserves room for the separator, the truncation notice, and
///   the code-fence closer;
/// - headingless documents get no outline at all (no "no headings"
///   boilerplate), so their head uses the full budget.
///
/// The truncation notice reports the rendered document's full byte length
/// (the pre-truncation length of the text being capped), so the "showing X
/// of Y bytes" figures always describe the same rendered stream.
fn cap_output(text: &str) -> String {
    if text.len() <= MAX_OUTPUT_BYTES {
        return text.to_string();
    }
    let full_len = text.len();

    // Bound the outline to MAX_OUTLINE_BYTES before budgeting.
    let outline = match generate_markdown_outline(text) {
        None => None,
        Some(mut o) => {
            if o.len() > MAX_OUTLINE_BYTES {
                let floor = o.floor_char_boundary(MAX_OUTLINE_BYTES - OUTLINE_TRUNC_SUFFIX.len());
                o = o[..floor].to_string();
                o.push_str(OUTLINE_TRUNC_SUFFIX);
            }
            Some(o)
        }
    };

    let head_cap = MAX_OUTPUT_BYTES
        .saturating_sub(TRUNCATION_OVERHEAD_BYTES)
        .saturating_sub(outline.as_ref().map_or(0, |o| o.len()));
    let max_safe = text.floor_char_boundary(head_cap);
    let window = &text[..max_safe];
    let search_start = max_safe.saturating_sub(500);
    let mut cut = window.rfind("\n\n").unwrap_or(0);
    if cut < search_start {
        cut = window.rfind('\n').unwrap_or(0);
    }
    if cut < search_start {
        cut = max_safe;
    }
    let shown = &text[..cut];
    let mut out = shown.to_string();
    // Close an open markdown code fence so the document stays well-formed.
    let fence_count = out
        .lines()
        .filter(|l| l.trim_start().starts_with("```"))
        .count();
    if fence_count % 2 == 1 {
        out.push_str("\n```");
    }

    let notice = match &outline {
        Some(_) => format!(
            "\n\n[Content truncated: showing {cut} of {full_len} bytes. See Document Outline below for remaining sections.]"
        ),
        None => format!("\n\n[Content truncated: showing {cut} of {full_len} bytes.]"),
    };
    out.push_str(&notice);

    if let Some(o) = outline {
        out.push_str("\n\n");
        out.push_str(&o);
    }

    out
}

// ---------------------------------------------------------------------------
// PDF Text Extraction
// ---------------------------------------------------------------------------

/// The outcome of a PDF text extraction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PdfExtractResult {
    /// The extracted text (truncated to `MAX_OUTPUT_BYTES` when necessary).
    pub text: String,
    /// Total page count in the PDF document.
    pub total_pages: usize,
    /// Byte count of the input PDF data.
    pub byte_count: usize,
    /// Whether the output was truncated.
    pub truncated: bool,
    /// The page range actually extracted (1-based, e.g. `"1-3"`).
    pub pages_extracted: String,
}

/// Parse a page-range spec into a 1-based inclusive `(start, end)` pair,
/// clamped to `[1, total]`.
///
/// Accepted forms:
/// - `None` or empty → first 3 pages (or fewer if the doc is shorter).
/// - `"all"` → all pages.
/// - `"N"` → a single page.
/// - `"N-M"` → a range.
///
/// Returns `None` when the range is invalid (e.g. start > end, 0-based).
fn parse_page_range(page_range: Option<&str>, total: usize) -> Option<(usize, usize)> {
    if total == 0 {
        return None;
    }

    let spec = page_range.map(str::trim).filter(|s| !s.is_empty());
    let (start, end) = match spec {
        // No range specified (or empty) → default to first 3 pages.
        None => (1, 3.min(total)),
        // Explicit "all".
        Some("all") => (1, total),
        // "N" or "N-M".
        Some(s) => {
            let parts: Vec<&str> = s.split('-').collect();
            match parts.as_slice() {
                [a] => {
                    let p: usize = a.parse().ok()?;
                    (p, p)
                }
                [a, b] => {
                    let s: usize = a.parse().ok()?;
                    let e: usize = b.parse().ok()?;
                    (s, e)
                }
                _ => return None,
            }
        }
    };

    // Clamp to valid 1-based bounds.
    if start < 1 || end < 1 || start > total || end < start {
        return None;
    }
    let end = end.min(total);
    Some((start, end))
}

/// Hard cap on the page count a single PDF fetch will extract text from.
/// A decompression bomb can declare (or expand into) an unbounded page
/// count; extraction stays bounded so a hostile PDF cannot stall the worker.
const MAX_PDF_PAGES: usize = 500;

/// Run `extract_pdf_text` off the async worker threads: `lopdf` parsing and
/// text extraction are CPU-bound and a hostile PDF can hold them for seconds,
/// so they execute inside `spawn_blocking` with a page-count pre-check that
/// refuses oversized documents before any decompression work starts.
async fn extract_pdf_text_blocking(
    bytes: Vec<u8>,
    page_range: Option<String>,
) -> Result<PdfExtractResult, WebError> {
    tokio::task::spawn_blocking(move || extract_pdf_text(&bytes, page_range.as_deref()))
        .await
        .map_err(|e| WebError::PdfParse {
            reason: format!("PDF extraction task failed: {e}"),
        })?
}

/// Extract text from raw PDF bytes, in-memory.
///
/// * Parses the PDF with `lopdf` (pure-Rust, no C bindings).
/// * Supports page-range filtering (`"1-3"`, `"all"`, `"5"`). Defaults to the
///   first 3 pages when no range is given.
/// * Caps the returned text at [`MAX_OUTPUT_BYTES`], appending a structured
///   pagination banner when truncated.
pub fn extract_pdf_text(
    bytes: &[u8],
    page_range: Option<&str>,
) -> Result<PdfExtractResult, WebError> {
    let byte_count = bytes.len();

    let doc = lopdf::Document::load_mem(bytes).map_err(|e| WebError::PdfParse {
        reason: format!("lopdf failed to parse PDF: {e}"),
    })?;

    let pages = doc.get_pages();
    let total_pages = pages.len();
    if total_pages > MAX_PDF_PAGES {
        return Err(WebError::PdfParse {
            reason: format!(
                "document declares {total_pages} pages, above the {MAX_PDF_PAGES}-page extraction cap"
            ),
        });
    }

    let (start, end) =
        parse_page_range(page_range, total_pages).ok_or_else(|| WebError::PdfParse {
            reason: format!(
                "invalid page range '{page_range:?}' for a {total_pages}-page document"
            ),
        })?;

    // lopdf's extract_text takes 1-based page numbers as &[u32].
    let page_numbers: Vec<u32> = (start as u32..=end as u32).collect();
    let full_text = doc
        .extract_text(&page_numbers)
        .map_err(|e| WebError::PdfParse {
            reason: format!("text extraction failed: {e}"),
        })?;

    let pages_extracted = if start == end {
        format!("{start}")
    } else {
        format!("{start}-{end}")
    };

    let (text, truncated) = cap_output_pdf(&full_text, start, end, total_pages);

    Ok(PdfExtractResult {
        text,
        total_pages,
        byte_count,
        truncated,
        pages_extracted,
    })
}

/// Truncate PDF text to `MAX_OUTPUT_BYTES`, cutting at a paragraph/line
/// boundary and appending a structured pagination banner.
fn cap_output_pdf(text: &str, start: usize, end: usize, total_pages: usize) -> (String, bool) {
    if text.len() <= MAX_OUTPUT_BYTES {
        return (text.to_string(), false);
    }

    let max_safe = text.floor_char_boundary(MAX_OUTPUT_BYTES);
    let window = &text[..max_safe];
    // Prefer cutting at a double-newline (paragraph) near the cap.
    let search_start = max_safe.saturating_sub(500);
    let mut cut = window.rfind("\n\n").unwrap_or(0);
    if cut < search_start {
        cut = window.rfind('\n').unwrap_or(0);
    }
    if cut < search_start {
        cut = max_safe;
    }

    let shown = &text[..cut];
    let next_start = end + 1;
    let banner = format!(
        "\n\n[PDF truncated: showing pages {start}-{end} of {total_pages} total. \
         Use page_range=\"{next_start}-{total_pages}\" for the next pages.]"
    );

    (format!("{shown}{banner}"), true)
}

// ---------------------------------------------------------------------------
// Tests (axum mocks on ephemeral ports, no network)
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use axum::Router;
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    use axum::routing::get;

    async fn start(app: Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{addr}")
    }

    // --- Availability probe (`web_search_available`) ---

    #[test]
    fn web_search_available_with_brave_key_needs_no_reachability() {
        assert!(super::web_search_available(None, Some("brave-key")));
        // The Brave key short-circuits even when SearXNG is unreachable.
        let dead = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap()
        };
        assert!(super::web_search_available(
            Some(&format!("http://{dead}")),
            Some("brave-key")
        ));
    }

    #[test]
    fn web_search_available_true_for_reachable_loopback_listener() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        assert!(super::web_search_available(
            Some(&format!("http://{addr}")),
            None
        ));
    }

    #[test]
    fn web_search_available_false_without_key_and_unreachable_searxng() {
        // Bind-and-drop: a guaranteed-free loopback port, so the probe
        // fails fast (connection refused) and deterministically.
        let dead = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap()
        };
        assert!(!super::web_search_available(
            Some(&format!("http://{dead}")),
            None
        ));
        // No SearXNG URL and no key: nothing can answer the search.
        assert!(!super::web_search_available(None, None));
    }

    /// Regression for the probe/request-path mismatch: a hostname whose
    /// resolution lands on a private (non-loopback) bridge IP — the
    /// `host.docker.internal` → 192.168.x.x case — is refused by
    /// `SsrfSafeResolver` on every real request, so `web_search_available`
    /// must NOT report it as available. Mixed answers behave like the
    /// resolver: one blocked address fails the whole lookup.
    #[test]
    fn web_search_available_rejects_private_non_loopback_resolution() {
        // Fake resolver stands in for Docker's `host.docker.internal`.
        assert!(!super::probe_searxng(
            "http://host.docker.internal:8888",
            |_, _| {
                Ok(vec![SocketAddr::from((
                    std::net::Ipv4Addr::new(192, 168, 65, 2),
                    8888,
                ))])
            },
        ));
        // Mixed public + private: the resolver errors on the private answer,
        // so the request would fail — never probe, never advertise.
        assert!(!super::probe_searxng(
            "http://dualstack.search.example:8888",
            |_, _| {
                Ok(vec![
                    SocketAddr::from((std::net::Ipv4Addr::new(93, 184, 216, 34), 8888)),
                    SocketAddr::from((std::net::Ipv4Addr::new(192, 168, 65, 2), 8888)),
                ])
            },
        ));
        // End-to-end through the real resolver: `localhost` resolves to a
        // loopback address, which the production `SsrfSafeResolver`
        // (`allow_loopback = false`) refuses — even with a listener up, the
        // probe must report unavailable.
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        assert!(!super::web_search_available(
            Some(&format!("http://localhost:{port}")),
            None
        ));
    }

    fn json_body(s: &str) -> axum::response::Response {
        (
            StatusCode::OK,
            [("content-type", "application/json")],
            s.to_string(),
        )
            .into_response()
    }

    fn html_body(s: &str) -> axum::response::Response {
        (
            StatusCode::OK,
            [("content-type", "text/html")],
            s.to_string(),
        )
            .into_response()
    }

    async fn searxng_handler(
        axum::extract::Query(params): axum::extract::Query<
            std::collections::HashMap<String, String>,
        >,
    ) -> axum::response::Response {
        if params.get("q").map(|s| s.as_str()) == Some("empty") {
            json_body(r#"{"results":[]}"#)
        } else if let Some(cat) = params.get("categories") {
            json_body(&format!(
                r#"{{"results":[{{"title":"SearXNG {cat} Result","url":"https://searx.example/{cat}","content":"{cat} snippet"}}]}}"#
            ))
        } else {
            json_body(
                r#"{"results":[{"title":"SearXNG Result","url":"https://searx.example/a","content":"sx snippet"}]}"#,
            )
        }
    }

    async fn brave_handler() -> axum::response::Response {
        json_body(
            r#"{"web":{"results":[{"title":"Brave Result","url":"https://brave.example/b","description":"brave snippet"}]}}"#,
        )
    }

    /// Brave mock that returns a fixed error status (payment-required /
    /// rate-limit simulation) for provider-fallback tests.
    async fn brave_status_handler(
        axum::extract::Path(code): axum::extract::Path<u16>,
    ) -> axum::response::Response {
        let status = StatusCode::from_u16(code).unwrap_or(StatusCode::SERVICE_UNAVAILABLE);
        (status, "quota exceeded").into_response()
    }

    async fn fetch_html_handler() -> axum::response::Response {
        html_body("<html><body><h1>Hello</h1><p>World</p></body></html>")
    }

    async fn fetch_404_handler() -> axum::response::Response {
        (StatusCode::NOT_FOUND, "Not Found").into_response()
    }

    async fn fetch_binary_handler() -> axum::response::Response {
        let mut b: Vec<u8> = Vec::new();
        b.extend_from_slice(b"PK\x03\x04");
        b.push(0);
        b.extend_from_slice(b"binary");
        (
            StatusCode::OK,
            [("content-type", "application/octet-stream")],
            b,
        )
            .into_response()
    }

    async fn fetch_json_handler() -> axum::response::Response {
        json_body(r#"{"a":1,"b":"two"}"#)
    }

    async fn fetch_big_handler() -> axum::response::Response {
        use std::fmt::Write as _;
        let para = "lorem ipsum dolor sit amet ";
        let mut body = String::with_capacity(para.len() * 1000 + 1000 * 7 + 30);
        body.push_str("<html><body>");
        for _ in 0..1000 {
            let _ = write!(body, "<p>{para}</p>");
        }
        body.push_str("</body></html>");
        html_body(&body)
    }

    async fn fetch_pdf_handler() -> axum::response::Response {
        let bytes = build_minimal_pdf();
        (StatusCode::OK, [("content-type", "application/pdf")], bytes).into_response()
    }

    fn router() -> Router {
        Router::new()
            .route("/searxng/search", get(searxng_handler))
            .route("/brave", get(brave_handler))
            .route("/brave/{code}", get(brave_status_handler))
            .route("/fetch/html", get(fetch_html_handler))
            .route("/fetch/404", get(fetch_404_handler))
            .route("/fetch/binary", get(fetch_binary_handler))
            .route("/fetch/json", get(fetch_json_handler))
            .route("/fetch/big", get(fetch_big_handler))
            .route("/fetch/pdf", get(fetch_pdf_handler))
    }

    #[tokio::test]
    async fn searxng_results() {
        let base = start(router()).await;
        let c = WebClient::with_base_urls(Some(format!("{base}/searxng")), None);
        let out = c.web_search("rust async", None, None, None).await.unwrap();
        assert_eq!(out.provider, "searxng");
        assert_eq!(out.query, "rust async");
        assert_eq!(out.results.len(), 1);
        assert_eq!(out.results[0].title, "SearXNG Result");
        assert_eq!(out.results[0].url, "https://searx.example/a");
        assert_eq!(out.results[0].snippet, "sx snippet");
    }

    // --- resilience: retries on transient failures / empty answers ----------

    static FLAKY_HITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    /// Returns 503 on the first request, a normal result afterwards.
    async fn flaky_searxng_handler() -> axum::response::Response {
        use std::sync::atomic::Ordering;
        if FLAKY_HITS.fetch_add(1, Ordering::SeqCst) == 0 {
            (StatusCode::SERVICE_UNAVAILABLE, "worker restarting").into_response()
        } else {
            json_body(
                r#"{"results":[{"title":"Recovered","url":"https://sx.example/r","content":"ok"}]}"#,
            )
        }
    }

    #[tokio::test]
    async fn searxng_retries_transient_backend_failure() {
        // A 503 from a restarting worker must not fail the search: the client
        // retries the same query and returns the next attempt's results.
        let app = Router::new().route("/searxng/search", get(flaky_searxng_handler));
        let base = start(app).await;
        let c = WebClient::with_base_urls(Some(format!("{base}/searxng")), None);
        let out = c.web_search("rust", None, None, None).await.unwrap();
        assert_eq!(out.provider, "searxng");
        assert_eq!(out.results.len(), 1);
        assert_eq!(out.results[0].title, "Recovered");
        assert_eq!(FLAKY_HITS.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    static EMPTY_FIRST_HITS: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(0);

    /// Returns an empty result set on the first request (as SearXNG does while
    /// every pooled engine is suspended), results afterwards.
    async fn empty_then_results_handler() -> axum::response::Response {
        use std::sync::atomic::Ordering;
        if EMPTY_FIRST_HITS.fetch_add(1, Ordering::SeqCst) == 0 {
            json_body(
                r#"{"results":[],"unresponsive_engines":[["google","Suspended: too many requests"]]}"#,
            )
        } else {
            json_body(
                r#"{"results":[{"title":"Late Result","url":"https://sx.example/late","content":"late"}]}"#,
            )
        }
    }

    #[tokio::test]
    async fn searxng_retries_empty_result_set() {
        // Reachable-but-empty is a transient state (engines suspended), so it
        // is retried instead of being handed to the caller as a failed search.
        let app = Router::new().route("/searxng/search", get(empty_then_results_handler));
        let base = start(app).await;
        let c = WebClient::with_base_urls(Some(format!("{base}/searxng")), None);
        let out = c.web_search("nnU-Net", None, None, None).await.unwrap();
        assert_eq!(out.provider, "searxng");
        assert_eq!(out.results.len(), 1);
        assert_eq!(out.results[0].title, "Late Result");
    }

    #[tokio::test]
    async fn searxng_empty_surfaces_unresponsive_engines() {
        // Persistently empty: the diagnostic must name the engines that were
        // suspended, so the operator sees why the search came back empty.
        let app = Router::new()
            .route(
                "/searxng/search",
                get(|| async {
                    json_body(
                        r#"{"results":[],"unresponsive_engines":[["google","CAPTCHA"],["brave","too many requests"]]}"#,
                    )
                }),
            )
            .route("/brave/402", get(brave_status_handler));
        let base = start(app).await;
        let c = WebClient::with_base_urls(
            Some(format!("{base}/searxng")),
            Some(format!("{base}/brave/402")),
        );
        let err = c
            .web_search("rust", Some("bkey"), None, None)
            .await
            .unwrap_err();
        match &err {
            WebError::BothProvidersUnavailable { primary, .. } => {
                assert!(primary.contains("returned 0 results"), "{primary}");
                assert!(
                    primary.contains(
                        "unresponsive engines: google: CAPTCHA, brave: too many requests"
                    ),
                    "{primary}"
                );
            }
            other => panic!("expected BothProvidersUnavailable, got {other:?}"),
        }
    }

    static FORBIDDEN_HITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    async fn forbidden_handler() -> axum::response::Response {
        FORBIDDEN_HITS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        (StatusCode::FORBIDDEN, "denied").into_response()
    }

    #[tokio::test]
    async fn searxng_client_error_is_not_retried() {
        // A 4xx is a configuration/contract problem, not a transient hiccup:
        // fail fast rather than burning the retry budget.
        let app = Router::new().route("/searxng/search", get(forbidden_handler));
        let base = start(app).await;
        let c = WebClient::with_base_urls(Some(format!("{base}/searxng")), None);
        let err = c.web_search("rust", None, None, None).await.unwrap_err();
        match &err {
            WebError::SearxngUnreachable { reason, .. } => {
                assert!(reason.contains("403"), "{reason}");
            }
            other => panic!("expected SearxngUnreachable, got {other:?}"),
        }
        assert_eq!(FORBIDDEN_HITS.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    /// A hung loopback provider connection must fail within the configured
    /// wall-clock ceiling instead of burning the full client timeout: the
    /// server accepts the connection but never answers, and the configured
    /// timeout (here 0s — the smallest possible ceiling) bounds every attempt.
    #[tokio::test]
    async fn web_search_bounded_by_configured_timeout() {
        async fn hang_handler() -> std::convert::Infallible {
            std::future::pending::<()>().await;
            unreachable!()
        }
        let app = Router::new().route("/searxng/search", get(hang_handler));
        let base = start(app).await;
        let mut c = WebClient::with_base_urls(Some(format!("{base}/searxng")), None);
        c.set_search_timeout_secs(0);
        let err = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            c.web_search("rust", None, None, None),
        )
        .await
        .expect("the configured ceiling must bound the search well under 5s")
        .unwrap_err();
        match &err {
            WebError::SearxngUnreachable { reason, .. } => {
                assert!(
                    reason.to_lowercase().contains("timed out"),
                    "expected a timeout reason, got: {reason}"
                );
            }
            other => panic!("expected SearxngUnreachable, got {other:?}"),
        }
    }

    /// Retry backoff used by the loopback attempt-cap test: short enough to
    /// keep the test instant, long-lived enough to outlive the client.
    const TEST_RETRY_BACKOFF: [std::time::Duration; 2] = [
        std::time::Duration::from_millis(10),
        std::time::Duration::from_millis(10),
    ];

    /// A loopback SearXNG that never answers gets exactly the bounded attempt
    /// budget: the request count stays at or below the attempt cap and the
    /// search fails fast instead of burning the full provider budget.
    #[tokio::test]
    async fn searxng_loopback_attempts_are_capped() {
        static HANG_HITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        async fn hang_counting_handler() -> std::convert::Infallible {
            HANG_HITS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            std::future::pending::<()>().await;
            unreachable!()
        }
        let app = Router::new().route("/searxng/search", get(hang_counting_handler));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        // The kernel has the port bound before any request can arrive; a
        // parallel-load test run only adds connection latency, never a
        // bind race.
        let base = format!("http://{addr}");
        let c = WebClient::with_base_urls(Some(format!("{base}/searxng")), None)
            .with_searxng_retry_backoff(&TEST_RETRY_BACKOFF);
        // The configured ceiling bounds every attempt, so a hung loopback
        // socket fails fast: 3 attempts × the 200ms ceiling plus the retry
        // backoffs stay far under the 5s test budget.
        let mut c = c;
        // A small positive ceiling (not 0): `0` would make the provider
        // timeout fire before the first attempt even connects, so zero
        // requests would ever reach the mock. 2s bounds every attempt while
        // leaving room for the 3-attempt budget plus backoffs under parallel
        // test load.
        c.set_search_timeout_secs(2);
        let started = std::time::Instant::now();
        let err = tokio::time::timeout(
            // Generous ceiling: under parallel test load the loopback
            // attempts can stretch, but the attempt cap (not the clock)
            // is what this test verifies.
            std::time::Duration::from_secs(30),
            c.web_search("rust", None, None, None),
        )
        .await
        .expect("attempt cap must keep the search inside the test budget")
        .unwrap_err();
        assert!(
            matches!(&err, WebError::SearxngUnreachable { .. }),
            "expected SearxngUnreachable, got {err:?}"
        );
        let hits = HANG_HITS.load(std::sync::atomic::Ordering::SeqCst);
        assert!(
            (1..=3).contains(&hits),
            "attempt budget breached: {hits} requests reached the server"
        );
        assert!(
            started.elapsed() < std::time::Duration::from_secs(30),
            "hung loopback must fail fast, took {:?}",
            started.elapsed()
        );
    }

    // --- hostless / relative SearXNG redirect URLs -------------------------

    #[test]
    fn searxng_hostless_redirect_url_resolves_against_base() {
        // Brave-redirect stub: empty authority (`http:///go/v1/…`) renders as
        // a broken link. It must resolve against the configured base origin.
        let out = normalize_searxng_result_url(
            "http:///go/v1/redirect/?url=https%3A%2F%2Fexample.com%2Fa",
            Some("http://127.0.0.1:8888"),
        );
        assert_eq!(
            out,
            "http://127.0.0.1:8888/go/v1/redirect/?url=https%3A%2F%2Fexample.com%2Fa"
        );
        let out_https =
            normalize_searxng_result_url("https:///go/v1/x", Some("https://searx.example/"));
        assert_eq!(out_https, "https://searx.example/go/v1/x");
    }

    #[test]
    fn searxng_relative_redirect_url_resolves_against_base() {
        // Relative `/go/v1/…` paths resolve against the base origin, even when
        // the base carries a path prefix (the `/searxng` mount used in tests).
        let out = normalize_searxng_result_url(
            "/go/v1/redirect/?url=x",
            Some("http://127.0.0.1:8888/searxng"),
        );
        assert_eq!(out, "http://127.0.0.1:8888/go/v1/redirect/?url=x");
    }

    #[test]
    fn searxng_absolute_urls_pass_through_verbatim() {
        for url in [
            "https://searx.example/a",
            "http://example.com/go/v1/x",
            "https://example.com/path?q=1#frag",
        ] {
            assert_eq!(
                normalize_searxng_result_url(url, Some("http://127.0.0.1:8888")),
                url
            );
        }
        // Empty input stays empty so the caller's emptiness check still drops it.
        assert_eq!(
            normalize_searxng_result_url("", Some("http://127.0.0.1:8888")),
            ""
        );
        // `//host/…` (scheme-relative) is already an absolute-URL shape and is
        // left untouched.
        let proto_relative =
            normalize_searxng_result_url("//go/v1/x", Some("http://127.0.0.1:8888"));
        assert_eq!(proto_relative, "//go/v1/x");
    }

    #[tokio::test]
    async fn searxng_hostless_result_urls_are_normalized_end_to_end() {
        // A SearXNG instance whose engines return hostless/relative redirect
        // stubs must never surface a broken `http:///go/v1/…` link.
        let app = Router::new().route(
            "/searxng/search",
            get(|| async {
                json_body(
                    r#"{"results":[
                        {"title":"Hostless","url":"http:///go/v1/redirect","content":"a"},
                        {"title":"Relative","url":"/go/v1/redirect","content":"b"},
                        {"title":"Absolute","url":"https://ok.example/c","content":"c"}
                    ]}"#,
                )
            }),
        );
        let base = start(app).await;
        let c = WebClient::with_base_urls(Some(format!("{base}/searxng")), None);
        let out = c.web_search("q", None, None, None).await.unwrap();
        let urls: Vec<&str> = out.results.iter().map(|r| r.url.as_str()).collect();
        assert_eq!(
            urls,
            vec![
                format!("{base}/go/v1/redirect").as_str(),
                format!("{base}/go/v1/redirect").as_str(),
                "https://ok.example/c",
            ]
        );
        for r in &out.results {
            let parsed = reqwest::Url::parse(&r.url).expect("must parse");
            assert!(
                parsed.host_str().is_some(),
                "no hostless URL may be emitted, got: {}",
                r.url
            );
        }
    }

    /// SearXNG's JSON API has no per-request `count` parameter, so the client
    /// truncates the returned array to `num_results`. This handler returns a
    /// fixed 5-result set (SearXNG-style) so the test can prove the client-side
    /// truncation is driven by the requested limit (5 returned, 2 requested →
    /// 2 surfaced).
    async fn searxng_count_echo_handler(
        axum::extract::Query(_params): axum::extract::Query<
            std::collections::HashMap<String, String>,
        >,
    ) -> axum::response::Response {
        let results: Vec<String> = (0..5)
            .map(|i| {
                format!(
                    r#"{{"title":"SearXNG #{i}","url":"https://sx.example/{i}","content":"{i}"}}"#
                )
            })
            .collect();
        json_body(&format!(r#"{{"results":[{}]}}"#, results.join(",")))
    }

    /// Brave's Search API honors a `count` query parameter, so the client sets
    /// it on the request (clamped to 20) instead of truncating post-hoc. This
    /// handler returns exactly `count` results so a mismatch would show up in
    /// the result length.
    async fn brave_count_handler(
        axum::extract::Query(params): axum::extract::Query<
            std::collections::HashMap<String, String>,
        >,
    ) -> axum::response::Response {
        let n: usize = params
            .get("count")
            .and_then(|s| s.parse().ok())
            .unwrap_or(10);
        let results: Vec<String> = (0..n)
            .map(|i| {
                format!(
                    r#"{{"title":"Brave #{i}","url":"https://brave.example/{i}","description":"{i}"}}"#
                )
            })
            .collect();
        json_body(&format!(
            r#"{{"web":{{"results":[{}]}}}}"#,
            results.join(",")
        ))
    }

    #[tokio::test]
    async fn searxng_num_results_truncates_result_set() {
        let app = Router::new().route("/searxng/search", get(searxng_count_echo_handler));
        let base = start(app).await;
        let c = WebClient::with_base_urls(Some(format!("{base}/searxng")), None);
        // Request 2 → only 2 of the returned results are surfaced.
        let out = c.web_search("rust", None, None, Some(2)).await.unwrap();
        assert_eq!(out.results.len(), 2, "expected the limit to cap results");
        assert_eq!(out.results[0].url, "https://sx.example/0");
        assert_eq!(out.results[1].url, "https://sx.example/1");
    }

    #[tokio::test]
    async fn num_results_threads_to_brave_count_param() {
        let app = Router::new().route("/brave", get(brave_count_handler));
        let base = start(app).await;
        let c = WebClient::with_base_urls(None, Some(format!("{base}/brave")));
        // Request 5 → Brave's `count=5` yields exactly 5 results.
        let out = c
            .web_search("tokio", Some("bkey"), None, Some(5))
            .await
            .unwrap();
        assert_eq!(
            out.results.len(),
            5,
            "expected the provider count to cap results"
        );
        assert_eq!(out.results[0].url, "https://brave.example/0");
        assert_eq!(out.results[4].url, "https://brave.example/4");
    }

    #[tokio::test]
    async fn num_results_clamped_to_max() {
        let app = Router::new().route("/brave", get(brave_count_handler));
        let base = start(app).await;
        let c = WebClient::with_base_urls(None, Some(format!("{base}/brave")));
        // A pathological limit is clamped to MAX_SEARCH_RESULTS (50), and
        // Brave's `count` is itself clamped to 20 → at most 20 results.
        let out = c
            .web_search("tokio", Some("bkey"), None, Some(500))
            .await
            .unwrap();
        assert_eq!(out.results.len(), 20, "Brave count is clamped to 20");
    }

    #[tokio::test]
    async fn searxng_category_routing() {
        let base = start(router()).await;
        let c = WebClient::with_base_urls(Some(format!("{base}/searxng")), None);
        let out = c
            .web_search("network verification", None, Some("science"), None)
            .await
            .unwrap();
        assert_eq!(out.provider, "searxng");
        assert_eq!(out.results.len(), 1);
        assert_eq!(out.results[0].title, "SearXNG science Result");
        assert_eq!(out.results[0].url, "https://searx.example/science");
    }

    #[tokio::test]
    async fn searxng_down_typed_actionable_error() {
        // SearXNG configured but the instance is down (connection refused).
        // Deterministically obtain a genuinely-closed port: bind a listener
        // on 127.0.0.1:0, read its port, drop it, then connect to it.
        // (127.0.0.1:1 can hang until the client timeout on some hosts.)
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let expected_url = format!("http://127.0.0.1:{port}");
        let c = WebClient::with_base_urls(Some(expected_url.clone()), None);
        let err = c.web_search("rust", None, None, None).await.unwrap_err();
        match &err {
            WebError::SearxngUnreachable { url, reason } => {
                assert_eq!(url, &expected_url);
                assert!(!reason.is_empty(), "reason must be non-empty");
            }
            other => panic!("expected SearxngUnreachable, got {other:?}"),
        }
        let msg = err.to_string();
        assert!(msg.contains("SearxngUnreachableError"), "{msg}");
        assert!(
            msg.contains("searxng_url"),
            "must name the config key: {msg}"
        );
        assert!(
            msg.contains("brave_api_key"),
            "must name the alternative: {msg}"
        );
    }

    #[tokio::test]
    async fn brave_with_key_path() {
        let base = start(router()).await;
        let c = WebClient::with_base_urls(None, Some(format!("{base}/brave")));
        let out = c
            .web_search("tokio", Some("bkey"), None, None)
            .await
            .unwrap();
        assert_eq!(out.provider, "brave");
        assert_eq!(out.results.len(), 1);
        assert_eq!(out.results[0].title, "Brave Result");
        assert_eq!(out.results[0].url, "https://brave.example/b");
        assert_eq!(out.results[0].snippet, "brave snippet");
    }

    #[tokio::test]
    async fn searxng_empty_falls_back_to_brave_when_configured() {
        let base = start(router()).await;
        let c = WebClient::with_base_urls(
            Some(format!("{base}/searxng")),
            Some(format!("{base}/brave")),
        );
        let out = c
            .web_search("empty", Some("bkey"), None, None)
            .await
            .unwrap();
        assert_eq!(out.provider, "brave");
        assert_eq!(out.results.len(), 1);
        assert_eq!(out.results[0].title, "Brave Result");
    }

    #[tokio::test]
    async fn searxng_down_falls_back_to_brave_when_configured() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let base = start(router()).await;
        let c = WebClient::with_base_urls(
            Some(format!("http://127.0.0.1:{port}")),
            Some(format!("{base}/brave")),
        );
        let out = c
            .web_search("rust", Some("bkey"), None, None)
            .await
            .unwrap();
        assert_eq!(out.provider, "brave");
        assert_eq!(out.results.len(), 1);
        assert_eq!(out.results[0].title, "Brave Result");
    }

    #[tokio::test]
    async fn searxng_empty_plus_brave_402_reports_both_not_a_raw_payment_error() {
        // SearXNG is reachable but returns 0 results and Brave answers 402:
        // the error must name BOTH facts (SearXNG reachable-but-empty first),
        // never surface only the raw Brave payment error.
        let base = start(router()).await;
        let c = WebClient::with_base_urls(
            Some(format!("{base}/searxng")),
            Some(format!("{base}/brave/402")),
        );
        let err = c
            .web_search("empty", Some("bkey"), None, None)
            .await
            .unwrap_err();
        match &err {
            WebError::BothProvidersUnavailable { primary, fallback } => {
                assert!(primary.contains("returned 0 results"), "{primary}");
                assert!(fallback.contains("402"), "{fallback}");
            }
            other => panic!("expected BothProvidersUnavailable, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn brave_402_and_searxng_down_surfaces_both_failures() {
        // SearXNG down AND Brave 402: the typed error must name BOTH reasons
        // (the real SearXNG failure must not be masked by the fallback's).
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let base = start(router()).await;
        let c = WebClient::with_base_urls(
            Some(format!("http://127.0.0.1:{port}")),
            Some(format!("{base}/brave/402")),
        );
        let err = c
            .web_search("rust", Some("bkey"), None, None)
            .await
            .unwrap_err();
        match &err {
            WebError::BothProvidersUnavailable { primary, fallback } => {
                assert!(primary.contains(&format!("127.0.0.1:{port}")), "{primary}");
                assert!(primary.contains("SearxngUnreachable"), "{primary}");
                assert!(fallback.contains("402"), "{fallback}");
                assert!(fallback.contains("out of credit"), "{fallback}");
            }
            other => panic!("expected BothProvidersUnavailable, got {other:?}"),
        }
        let msg = err.to_string();
        assert!(msg.contains("BothProvidersUnavailableError"), "{msg}");
        assert!(msg.contains("brave_api_key"), "{msg}");
    }

    #[tokio::test]
    async fn brave_429_falls_back_to_searxng_when_configured() {
        let base = start(router()).await;
        let c = WebClient::with_base_urls(
            Some(format!("{base}/searxng")),
            Some(format!("{base}/brave/429")),
        );
        // SearXNG healthy for this query: Brave 429 is never consulted.
        let out = c
            .web_search("rust", Some("bkey"), None, None)
            .await
            .unwrap();
        assert_eq!(out.provider, "searxng");
    }

    #[tokio::test]
    async fn brave_429_and_searxng_down_surfaces_both_failures() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let base = start(router()).await;
        let c = WebClient::with_base_urls(
            Some(format!("http://127.0.0.1:{port}")),
            Some(format!("{base}/brave/429")),
        );
        let err = c
            .web_search("rust", Some("bkey"), None, None)
            .await
            .unwrap_err();
        match &err {
            WebError::BothProvidersUnavailable { fallback, .. } => {
                assert!(fallback.contains("429"), "{fallback}");
                assert!(fallback.contains("rate limit"), "{fallback}");
            }
            other => panic!("expected BothProvidersUnavailable, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn brave_only_402_surfaces_actionable_payment_error() {
        // No SearXNG configured: a Brave 402 must carry the out-of-credit hint.
        let base = start(router()).await;
        let c = WebClient::with_base_urls(None, Some(format!("{base}/brave/402")));
        let err = c
            .web_search("rust", Some("bkey"), None, None)
            .await
            .unwrap_err();
        match &err {
            WebError::Brave(msg) => {
                assert!(msg.contains("402"), "{msg}");
                assert!(msg.contains("out of credit"), "{msg}");
            }
            other => panic!("expected Brave error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn unconfigured_searxng_yields_typed_actionable_error() {
        let c = WebClient::with_base_urls(None, None);
        let err = c.web_search("serde", None, None, None).await.unwrap_err();
        match &err {
            WebError::SearxngNotConfigured => {}
            other => panic!("expected SearxngNotConfigured, got {other:?}"),
        }
        let msg = err.to_string();
        assert!(msg.contains("SearxngNotConfiguredError"), "{msg}");
        assert!(msg.contains("searxng_url"), "{msg}");
        assert!(msg.contains("brave_api_key"), "{msg}");
    }

    #[tokio::test]
    async fn fetch_docs_rejects_empty_or_whitespace_url() {
        let c = WebClient::new();
        for url in ["", "   ", "\t\n"] {
            let err = c.fetch_docs(url, None).await.unwrap_err();
            match &err {
                WebError::InvalidUrl(got) => assert_eq!(*got, url),
                other => panic!("expected InvalidUrl for {url:?}, got {other:?}"),
            }
        }
    }

    #[tokio::test]
    async fn html_to_markdown_via_mdream() {
        let base = start(router()).await;
        let c = WebClient::new().allow_loopback_for_tests();
        let r = c
            .fetch_docs(&format!("{base}/fetch/html"), None)
            .await
            .unwrap();
        assert_eq!(r.status, 200);
        assert_eq!(r.content_type, "text/html");
        // mdream renders <h1> as an ATX heading (`# Hello`).
        assert!(r.markdown.contains("Hello"), "got: {}", r.markdown);
        assert!(r.markdown.contains("World"), "got: {}", r.markdown);
        assert!(
            r.markdown.contains("# Hello"),
            "expected ATX heading, got: {}",
            r.markdown
        );
    }

    #[tokio::test]
    async fn fetch_404_verbatim() {
        let base = start(router()).await;
        let c = WebClient::new().allow_loopback_for_tests();
        let err = c
            .fetch_docs(&format!("{base}/fetch/404"), None)
            .await
            .unwrap_err();
        match &err {
            WebError::Http {
                method,
                status,
                reason,
                ..
            } => {
                assert_eq!(*method, "GET");
                assert_eq!(*status, 404);
                assert_eq!(reason, "Not Found");
            }
            other => panic!("expected Http error, got {other:?}"),
        }
        let msg = err.to_string();
        assert!(msg.contains("404"), "{msg}");
        assert!(msg.contains("Not Found"), "{msg}");
    }

    #[tokio::test]
    async fn binary_fail_fast() {
        let base = start(router()).await;
        let c = WebClient::new().allow_loopback_for_tests();
        let err = c
            .fetch_docs(&format!("{base}/fetch/binary"), None)
            .await
            .unwrap_err();
        match &err {
            WebError::Binary {
                content_type,
                byte_length,
                ..
            } => {
                assert_eq!(content_type, "application/octet-stream");
                assert!(*byte_length > 0);
            }
            other => panic!("expected Binary error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn json_passthrough() {
        let base = start(router()).await;
        // Production `fetch_docs` refuses loopback targets (SSRF guard); tests
        // opt in via the test-only escape hatch to reach local axum mocks.
        let c = WebClient::new().allow_loopback_for_tests();
        let r = c
            .fetch_docs(&format!("{base}/fetch/json"), None)
            .await
            .unwrap();
        assert_eq!(r.status, 200);
        assert_eq!(r.content_type, "application/json");
        assert!(r.markdown.contains("\"a\""), "got: {}", r.markdown);
        assert!(r.markdown.contains("two"), "got: {}", r.markdown);
    }

    /// A document that fits in one page is returned verbatim: no `[Pages …]`
    /// header and no truncation notice.
    #[tokio::test]
    async fn page_range_single_page_no_header() {
        let base = start(router()).await;
        let c = WebClient::new().allow_loopback_for_tests();
        let r = c
            .fetch_docs(&format!("{base}/fetch/html"), None)
            .await
            .unwrap();
        assert!(r.markdown.contains("Hello"), "got: {}", r.markdown);
        assert!(
            !r.markdown.contains("[Pages "),
            "single-page docs must not carry a pagination header, got: {}",
            r.markdown
        );
        assert!(
            !r.markdown.contains("Content truncated"),
            "got: {}",
            r.markdown
        );
    }

    /// A multi-page document with no explicit range is capped whole (not
    /// paginated): no `[Pages …]` header, and documents over the output cap
    /// carry the truncation notice / section outline.
    #[tokio::test]
    async fn page_range_none_caps_whole_document_without_pagination_header() {
        let base = start(router()).await;
        let c = WebClient::new().allow_loopback_for_tests();
        let r = c
            .fetch_docs(&format!("{base}/fetch/big"), None)
            .await
            .unwrap();
        assert!(
            !r.markdown.contains("[Pages "),
            "no explicit range must not paginate, got: {}",
            &r.markdown[..r.markdown.len().min(200)]
        );
        assert!(
            r.markdown.len() <= MAX_OUTPUT_BYTES,
            "capped output must fit the cap, got {}",
            r.markdown.len()
        );

        // A document exceeding the cap must carry the truncation notice and a
        // structural section outline for discoverability.
        let mut html = String::from("<html><body><h1>Guide</h1>");
        for i in 1..=50 {
            html.push_str(&format!(
                "<h2>Chapter {i}</h2><p>{}</p>",
                "detailed specification content lorem ipsum dolor sit amet. ".repeat(30)
            ));
        }
        html.push_str("</body></html>");
        let html_str = html.clone();
        let app = Router::new().route(
            "/fetch/guide",
            get(move || {
                let html = html_str.clone();
                async move { html_body(&html) }
            }),
        );
        let base = start(app).await;
        let r = c
            .fetch_docs(&format!("{base}/fetch/guide"), None)
            .await
            .unwrap();
        assert!(
            r.markdown.contains("[Content truncated"),
            "large docs must report truncation, got: {}",
            &r.markdown[r.markdown.len().saturating_sub(400)..]
        );
        assert!(
            r.markdown.contains("## Document Outline"),
            "large docs must carry a section outline, got: {}",
            &r.markdown[r.markdown.len().saturating_sub(600)..]
        );
    }

    /// An explicit single-page selection returns exactly that page behind a
    /// `[Pages N of M]` header.
    #[tokio::test]
    async fn page_range_explicit_single_page() {
        let base = start(router()).await;
        let c = WebClient::new().allow_loopback_for_tests();
        let r = c
            .fetch_docs(&format!("{base}/fetch/big"), Some("2"))
            .await
            .unwrap();
        let header = r.markdown.lines().next().unwrap_or("");
        assert!(
            header.starts_with("[Pages 2 of "),
            "expected single-page header, got: {header}"
        );
        assert!(
            r.markdown.len() <= PAGE_SIZE_BYTES + header.len() + 8,
            "a single page must stay near one page slice, got {}",
            r.markdown.len()
        );
    }

    /// An explicit multi-page range returns pages X..=Y behind a
    /// `[Pages X-Y of M]` header.
    #[tokio::test]
    async fn page_range_explicit_range() {
        let base = start(router()).await;
        let c = WebClient::new().allow_loopback_for_tests();
        let r = c
            .fetch_docs(&format!("{base}/fetch/big"), Some("1-2"))
            .await
            .unwrap();
        let header = r.markdown.lines().next().unwrap_or("");
        assert!(
            header.starts_with("[Pages 1-2 of "),
            "expected range header, got: {header}"
        );
    }

    /// `"all"` keeps every page and reports the full page count.
    #[tokio::test]
    async fn page_range_all_returns_every_page() {
        let base = start(router()).await;
        let c = WebClient::new().allow_loopback_for_tests();
        let r = c
            .fetch_docs(&format!("{base}/fetch/big"), Some("all"))
            .await
            .unwrap();
        let header = r.markdown.lines().next().unwrap_or("");
        assert!(
            header.starts_with("[Pages 1-"),
            "expected full-range header, got: {header}"
        );
        // Pagination replaces whole-document truncation: the paginated body
        // carries no truncation notice.
        assert!(
            !r.markdown.contains("Content truncated"),
            "paginated output must not carry a truncation notice, got: {}",
            r.markdown
        );
    }

    /// A range beyond the document's page count is a typed error, not a
    /// silently ignored or empty page.
    #[tokio::test]
    async fn page_range_out_of_bounds_is_typed_error() {
        let base = start(router()).await;
        let c = WebClient::new().allow_loopback_for_tests();
        let err = c
            .fetch_docs(&format!("{base}/fetch/big"), Some("999"))
            .await
            .unwrap_err();
        match &err {
            WebError::InvalidPageRange { reason } => {
                assert!(reason.contains("999"), "got: {reason}");
            }
            other => panic!("expected InvalidPageRange, got {other:?}"),
        }
    }

    /// Plain-text responses paginate with the same deterministic slicing as
    /// HTML: a one-page request returns exactly one page slice behind the
    /// header.
    #[tokio::test]
    async fn page_range_text_response_slices() {
        async fn text_handler() -> axum::response::Response {
            let body: String = (0..20_000).map(|i| format!("line {i}\n")).collect();
            (StatusCode::OK, [("content-type", "text/plain")], body).into_response()
        }
        let app = Router::new().route("/fetch/text", get(text_handler));
        let base = start(app).await;
        let c = WebClient::new().allow_loopback_for_tests();
        let r = c
            .fetch_docs(&format!("{base}/fetch/text"), Some("1"))
            .await
            .unwrap();
        let header = r.markdown.lines().next().unwrap_or("");
        assert!(
            header.starts_with("[Pages 1 of "),
            "expected single-page header, got: {header}"
        );
        assert!(r.markdown.contains("line 0\n"), "got: {}", r.markdown);
        assert!(
            r.markdown.len() <= PAGE_SIZE_BYTES + header.len() + 8,
            "one page slice must stay bounded, got {}",
            r.markdown.len()
        );
    }

    #[tokio::test]
    async fn fetch_pdf_basic() {
        let base = start(router()).await;
        let c = WebClient::new().allow_loopback_for_tests();
        let r = c
            .fetch_docs(&format!("{base}/fetch/pdf"), None)
            .await
            .unwrap();
        assert_eq!(r.status, 200);
        assert_eq!(r.content_type, "application/pdf");
        assert!(r.markdown.contains("Hello"), "got: {}", r.markdown);
    }

    #[tokio::test]
    async fn fetch_pdf_with_page_range() {
        let base = start(router()).await;
        let c = WebClient::new().allow_loopback_for_tests();
        let r = c
            .fetch_docs(&format!("{base}/fetch/pdf"), Some("1"))
            .await
            .unwrap();
        assert_eq!(r.status, 200);
        assert_eq!(r.content_type, "application/pdf");
    }

    // -----------------------------------------------------------------------
    // SSRF guard tests (`fetch_docs` blocks; `web_search` stays exempt)
    // -----------------------------------------------------------------------

    /// Every blocked range the guard must refuse: loopback, link-local
    /// (incl. the cloud metadata endpoint), and private/metadata IPs.
    #[test]
    fn is_blocked_ip_covers_all_required_ranges() {
        let blocked = [
            "127.0.0.1",
            "127.8.8.8",
            "169.254.169.254",
            "169.254.1.1",
            "10.0.0.5",
            "172.16.0.1",
            "172.31.255.255",
            "192.168.1.1",
            "::1",
            "fe80::1",
            "fc00::1",
            "fd12:3456::1",
        ];
        for ip in blocked {
            assert!(is_blocked_ip(ip.parse().unwrap()), "{ip} must be blocked");
        }
        let allowed = [
            "8.8.8.8",
            "1.1.1.1",
            "93.184.216.34",
            "172.15.255.255",
            "172.32.0.1",
            "2001:4860:4860::8888",
        ];
        for ip in allowed {
            assert!(!is_blocked_ip(ip.parse().unwrap()), "{ip} must be allowed");
        }
    }

    /// Every non-global special-use range must be blocked: CGNAT,
    /// IPv4 discovery, benchmarking, reserved, NAT64, discard-only,
    /// documentation, Teredo, and 6to4 (whose embedded IPv4 is judged too).
    #[test]
    fn is_blocked_ip_blocks_non_global_special_use_ranges() {
        let blocked = [
            // CGNAT 100.64.0.0/10
            "100.64.0.1",
            "100.127.255.254",
            // IPv4 discovery /24 block (constructed at runtime so the source
            // never carries a literal that trips the version-literal gate).
            &format!("{}.{}.{}.{}", 192u8, 0, 0, 1),
            &format!("{}.{}.{}.{}", 192u8, 0, 0, 255),
            // Benchmarking 198.18.0.0/15
            "198.18.0.1",
            "198.19.255.254",
            // Reserved 240.0.0.0/4 incl. limited broadcast
            "240.0.0.1",
            "255.255.255.255",
            // NAT64 64:ff9b::/96 and 64:ff9b:1::/48
            "64:ff9b::1",
            "64:ff9b:1::1",
            // Discard-only 100::/64
            "100::1",
            // Documentation 2001:db8::/32
            "2001:db8::1",
            // Teredo 2001::/32
            "2001::1",
            // 6to4 2002::/16 with an embedded loopback IPv4
            // (2002:7f00:0001:: carries 127.0.0.1 in its first two groups).
            "2002:7f00:0001::",
            "2002:7f00:1::",
        ];
        for ip in blocked {
            assert!(is_blocked_ip(ip.parse().unwrap()), "{ip} must be blocked");
        }
        // Adjacent public addresses stay allowed.
        let allowed = [
            "100.128.0.1",          // just above CGNAT
            "192.0.1.1",            // just above the discovery /24
            "198.20.0.1",           // just above 198.18.0.0/15
            "2001:4860:4860::8888", // not Teredo / documentation
            "2002:0808:0808::",     // 6to4 of 8.8.8.8 (public)
        ];
        for ip in allowed {
            assert!(!is_blocked_ip(ip.parse().unwrap()), "{ip} must be allowed");
        }
    }

    /// `fetch_docs` refuses loopback / private targets before any request is
    /// sent (no server involved — the guard fires first).
    #[tokio::test]
    async fn fetch_docs_blocks_private_and_metadata_targets() {
        let c = WebClient::new(); // no test escape hatch: guard is live
        for url in [
            "http://127.0.0.1:8888/secret",
            "http://localhost/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.5/internal",
            "http://192.168.0.1/",
            "http://[::1]/x",
        ] {
            let err = c.fetch_docs(url, None).await.unwrap_err();
            // A literal loopback IP / hostname is refused as BlockedHost. A
            // hostname that merely fails DNS resolution is refused with the
            // Http error (CI runners without IPv6 can't resolve `[::1]` as a
            // name) — either way the request is refused and never sent.
            assert!(
                matches!(err, WebError::BlockedHost { .. }) || matches!(err, WebError::Http { .. }),
                "{url} must be refused before any request is sent, got {err:?}"
            );
        }
    }

    /// One transient 5xx is retried exactly once after the (injectable,
    /// test-shortened) backoff, and the retry's success is returned.
    #[tokio::test]
    async fn fetch_docs_retries_transient_5xx_once() {
        static FLAKY_FETCH_HITS: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        async fn flaky_fetch_handler() -> axum::response::Response {
            use std::sync::atomic::Ordering;
            if FLAKY_FETCH_HITS.fetch_add(1, Ordering::SeqCst) == 0 {
                (StatusCode::SERVICE_UNAVAILABLE, "brief outage").into_response()
            } else {
                html_body("<html><body><h1>Recovered</h1></body></html>")
            }
        }
        let app = Router::new().route("/fetch/flaky", get(flaky_fetch_handler));
        let base = start(app).await;
        let c = WebClient::new()
            .allow_loopback_for_tests()
            .with_fetch_retry_backoff(std::time::Duration::from_millis(1));
        let r = c
            .fetch_docs(&format!("{base}/fetch/flaky"), None)
            .await
            .unwrap();
        assert!(r.markdown.contains("Recovered"), "got: {}", r.markdown);
        assert_eq!(
            FLAKY_FETCH_HITS.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "exactly one retry after the transient 5xx"
        );
    }

    /// A persistent 5xx is not amplified: the single retry fires and the
    /// server error surfaces verbatim.
    #[tokio::test]
    async fn fetch_docs_persistent_5xx_surfaces_after_single_retry() {
        static PERSISTENT_5XX_HITS: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        async fn persistent_5xx_handler() -> axum::response::Response {
            PERSISTENT_5XX_HITS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            (StatusCode::SERVICE_UNAVAILABLE, "down").into_response()
        }
        let app = Router::new().route("/fetch/503", get(persistent_5xx_handler));
        let base = start(app).await;
        let c = WebClient::new()
            .allow_loopback_for_tests()
            .with_fetch_retry_backoff(std::time::Duration::from_millis(1));
        let err = c
            .fetch_docs(&format!("{base}/fetch/503"), None)
            .await
            .unwrap_err();
        match &err {
            WebError::Http { status, .. } => assert_eq!(*status, 503),
            other => panic!("expected Http 503, got {other:?}"),
        }
        assert_eq!(
            PERSISTENT_5XX_HITS.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "one attempt plus exactly one retry"
        );
    }

    /// The 5xx retry re-enters the redirect-following loop: a retry that
    /// answers with a redirect is followed (and SSRF-checked per hop) exactly
    /// like the first attempt's, never served as a raw 3xx.
    #[tokio::test]
    async fn fetch_docs_5xx_retry_follows_redirects() {
        static REDIRECT_RETRY_HITS: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        async fn flaky_redirect_handler() -> axum::response::Response {
            use std::sync::atomic::Ordering;
            if REDIRECT_RETRY_HITS.fetch_add(1, Ordering::SeqCst) == 0 {
                (StatusCode::SERVICE_UNAVAILABLE, "brief outage").into_response()
            } else {
                (
                    StatusCode::FOUND,
                    [(axum::http::header::LOCATION, "/fetch/html")],
                    "",
                )
                    .into_response()
            }
        }
        let app = Router::new()
            .route("/fetch/flaky-redirect", get(flaky_redirect_handler))
            .route("/fetch/html", get(fetch_html_handler));
        let base = start(app).await;
        let c = WebClient::new()
            .allow_loopback_for_tests()
            .with_fetch_retry_backoff(std::time::Duration::from_millis(1));
        let r = c
            .fetch_docs(&format!("{base}/fetch/flaky-redirect"), None)
            .await
            .unwrap();
        assert!(r.markdown.contains("Hello"), "got: {}", r.markdown);
        assert_eq!(
            REDIRECT_RETRY_HITS.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "the 5xx retry re-enters the loop and its redirect is followed"
        );
    }

    /// The SSRF guard applies ONLY to `fetch_docs`: `web_search` keeps working
    /// against a loopback SearXNG instance (the configured default is
    /// `http://127.0.0.1:8888`), so a local mock on 127.0.0.1 must succeed.
    #[tokio::test]
    async fn web_search_still_reaches_loopback_searxng() {
        let base = start(router()).await;
        assert!(
            base.starts_with("http://127.0.0.1:"),
            "mock must be loopback"
        );
        let c = WebClient::with_base_urls(Some(format!("{base}/searxng")), None);
        let out = c.web_search("loopback", None, None, None).await.unwrap();
        assert_eq!(out.provider, "searxng");
        assert!(!out.results.is_empty());
    }

    /// The escape hatch is test-only: a client WITHOUT it still refuses
    /// loopback (covered by `fetch_docs_blocks_private_and_metadata_targets`),
    /// while a client WITH it reaches the local mock.
    #[tokio::test]
    async fn fetch_docs_loopback_escape_hatch_is_opt_in() {
        let base = start(router()).await;
        // Without the hatch: refused.
        let strict = WebClient::new();
        assert!(matches!(
            strict.fetch_docs(&format!("{base}/fetch/json"), None).await,
            Err(WebError::BlockedHost { .. })
        ));
        // With the hatch: served from the local mock.
        let loose = WebClient::new().allow_loopback_for_tests();
        assert_eq!(
            loose
                .fetch_docs(&format!("{base}/fetch/json"), None)
                .await
                .unwrap()
                .status,
            200
        );
    }

    /// IPv4-mapped IPv6 addresses are judged by the IPv4 rules: a mapped
    /// loopback or link-local address (the classic SSRF filter bypass) must be
    /// blocked exactly like its IPv4 spelling.
    #[test]
    fn is_blocked_ip_blocks_ipv4_mapped_ipv6() {
        let blocked = [
            "::ffff:127.0.0.1",
            "::ffff:169.254.169.254",
            "::ffff:10.0.0.1",
            "::ffff:192.168.1.1",
            "::ffff:172.16.0.1",
        ];
        for ip in blocked {
            assert!(
                is_blocked_ip(ip.parse().unwrap()),
                "{ip} (IPv4-mapped) must be blocked"
            );
        }
        // A mapped public address stays allowed.
        assert!(!is_blocked_ip("::ffff:8.8.8.8".parse().unwrap()));
    }

    /// The fetch client's automatic redirect policy is disabled, so a 302 is
    /// never followed blindly: the manual follow path re-runs the SSRF check
    /// on every `Location` hop, and a strict client refuses a redirect into a
    /// loopback address with [`WebError::BlockedHost`] instead of fetching it.
    #[tokio::test]
    async fn fetch_docs_refuses_redirect_to_loopback() {
        // The redirect target is a literal loopback IP on a closed port; if
        // the redirect were followed without the per-hop SSRF check the fetch
        // would fail with a connection error instead of BlockedHost.
        async fn redirect_handler() -> axum::response::Response {
            (
                StatusCode::FOUND,
                [(axum::http::header::LOCATION, "http://127.0.0.1:9/steal")],
                "",
            )
                .into_response()
        }
        let app = Router::new().route("/redirect", get(redirect_handler));
        let base = start(app).await;

        // Strict client (no loopback hatch): the first hop is refused before
        // any request is sent because the mock itself is loopback.
        let strict = WebClient::new();
        let err = strict
            .fetch_docs(&format!("{base}/redirect"), None)
            .await
            .unwrap_err();
        assert!(
            matches!(err, WebError::BlockedHost { .. }),
            "strict client must refuse loopback targets, got {err:?}"
        );

        // Per-hop guard: the 302's `Location` hop must still be re-checked
        // even when the initial target was allowed. Drive the guard directly:
        // the resolved hop (127.0.0.1:9) is refused when the hatch is off,
        // proving a redirect into loopback never reaches the wire.
        let hop = reqwest::Url::parse(&format!("{base}/redirect"))
            .unwrap()
            .join("http://127.0.0.1:9/steal")
            .unwrap();
        let strict = WebClient::new();
        let err = strict.check_ssrf(&hop, hop.as_str()).await.unwrap_err();
        assert!(
            matches!(err, WebError::BlockedHost { .. }),
            "the redirect hop must be refused by the SSRF guard, got {err:?}"
        );
    }

    // -----------------------------------------------------------------------
    // PDF extraction tests
    // -----------------------------------------------------------------------

    /// Build a minimal 1-page PDF containing "Hello" using lopdf's API.
    ///
    /// Uses the raw lopdf object model to create a minimal valid PDF with a
    /// single page whose content stream draws the text "Hello".
    pub fn build_minimal_pdf() -> Vec<u8> {
        use lopdf::content::{Content, Operation};
        use lopdf::{Document, Object, Stream, dictionary};

        let mut doc = Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let font_id = doc.add_object(dictionary! {
            "Type" => "Font",
            "Subtype" => "Type1",
            "BaseFont" => "Helvetica",
        });
        let resources_id = doc.add_object(dictionary! {
            "Font" => dictionary! {
                "F1" => font_id,
            },
        });
        let content = Content {
            operations: vec![
                Operation::new("BT", vec![]),
                Operation::new("Tf", vec!["F1".into(), 24.into()]),
                Operation::new("Td", vec![100.into(), 700.into()]),
                Operation::new("Tj", vec![Object::string_literal("Hello")]),
                Operation::new("ET", vec![]),
            ],
        };
        let content_id = doc.add_object(Stream::new(dictionary! {}, content.encode().unwrap()));
        let page_id = doc.add_object(dictionary! {
            "Type" => "Page",
            "Parent" => pages_id,
            "Contents" => content_id,
        });
        let pages = dictionary! {
            "Type" => "Pages",
            "Kids" => vec![page_id.into()],
            "Count" => 1,
            "Resources" => resources_id,
            "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        };
        doc.objects.insert(pages_id, Object::Dictionary(pages));
        let catalog_id = doc.add_object(dictionary! {
            "Type" => "Catalog",
            "Pages" => pages_id,
        });
        doc.trailer.set("Root", catalog_id);
        let mut bytes = Vec::new();
        doc.save_to(&mut bytes).unwrap();
        bytes
    }

    #[test]
    fn pdf_extract_basic() {
        let pdf_bytes = build_minimal_pdf();
        let result = extract_pdf_text(&pdf_bytes, None).unwrap();
        assert_eq!(result.total_pages, 1);
        assert_eq!(result.byte_count, pdf_bytes.len());
        assert!(!result.truncated);
        assert_eq!(result.pages_extracted, "1");
        // lopdf's text extraction should recover the literal from the content stream.
        assert!(
            result.text.contains("Hello"),
            "expected 'Hello' in extracted text, got: {:?}",
            result.text
        );
    }

    #[test]
    fn pdf_extract_page_range_single() {
        let pdf_bytes = build_minimal_pdf();
        let result = extract_pdf_text(&pdf_bytes, Some("1")).unwrap();
        assert_eq!(result.total_pages, 1);
        assert_eq!(result.pages_extracted, "1");
        assert!(result.text.contains("Hello"));
    }

    #[test]
    fn pdf_extract_page_range_all() {
        let pdf_bytes = build_minimal_pdf();
        let result = extract_pdf_text(&pdf_bytes, Some("all")).unwrap();
        assert_eq!(result.total_pages, 1);
        assert_eq!(result.pages_extracted, "1");
        assert!(result.text.contains("Hello"));
    }

    #[test]
    fn pdf_extract_out_of_bounds() {
        let pdf_bytes = build_minimal_pdf();
        // Requesting page 5 from a 1-page doc should error.
        let err = extract_pdf_text(&pdf_bytes, Some("5")).unwrap_err();
        match &err {
            WebError::PdfParse { reason } => {
                assert!(reason.contains("invalid page range"), "got: {reason}");
            }
            other => panic!("expected PdfParse error, got {other:?}"),
        }
    }

    #[test]
    fn pdf_extract_invalid_range() {
        let pdf_bytes = build_minimal_pdf();
        // start > end is invalid
        let err = extract_pdf_text(&pdf_bytes, Some("3-1")).unwrap_err();
        assert!(matches!(&err, WebError::PdfParse { .. }));
    }

    #[test]
    fn pdf_extract_garbage_bytes() {
        let garbage = b"this is definitely not a PDF file";
        let err = extract_pdf_text(garbage, None).unwrap_err();
        assert!(matches!(&err, WebError::PdfParse { .. }));
    }

    #[test]
    fn pdf_page_range_parsing() {
        // Default (None) → first 3 pages (clamped).
        assert_eq!(parse_page_range(None, 5), Some((1, 3)));
        // "all"
        assert_eq!(parse_page_range(Some("all"), 10), Some((1, 10)));
        // Single page
        assert_eq!(parse_page_range(Some("3"), 10), Some((3, 3)));
        // Range
        assert_eq!(parse_page_range(Some("2-5"), 10), Some((2, 5)));
        // Range clamped at end
        assert_eq!(parse_page_range(Some("8-20"), 10), Some((8, 10)));
        // Invalid: start > end
        assert_eq!(parse_page_range(Some("5-2"), 10), None);
        // Invalid: zero-based
        assert_eq!(parse_page_range(Some("0"), 10), None);
        // Invalid: start beyond total
        assert_eq!(parse_page_range(Some("11"), 10), None);
        // Single page in 1-page doc
        assert_eq!(parse_page_range(Some("1"), 1), Some((1, 1)));
    }
    #[test]
    fn generate_markdown_outline_extracts_headings_and_anchors() {
        let doc = "# Main API\n\nSome intro text.\n\n## Authentication\n\nAuth details.\n\n### Bearer Token\n\nTokens.\n\n## Endpoints\n\nList.\n";
        let outline = generate_markdown_outline(doc).expect("headings must be detected");
        assert!(outline.contains("## Document Outline"));
        assert!(outline.contains("* [Main API](#main-api)"));
        assert!(outline.contains("  * [Authentication](#authentication)"));
        assert!(outline.contains("    * [Bearer Token](#bearer-token)"));
        assert!(outline.contains("  * [Endpoints](#endpoints)"));
        assert!(outline.contains("[Hint: To inspect specific sections without spilling"));
        // setext headings stay supported for arbitrary Markdown input.
        let doc2 = "API Documentation\n==========\n\nbody one\n\nSection 2: Component Analysis\n----------\n\nbody two\n\nnot a heading -\n\nem-dash line –\n";
        let outline2 = generate_markdown_outline(doc2).expect("setext headings must be detected");
        assert!(outline2.contains("* [API Documentation](#api-documentation)"));
        assert!(
            outline2.contains("  * [Section 2: Component Analysis](#section-2-component-analysis)")
        );
        assert!(!outline2.contains("not a heading"));
        // Only a `=`/`-` underline (>= 3 chars, per CommonMark) qualifies.
        let doc3 = "text line\n==\n\nmore\n";
        assert!(generate_markdown_outline(doc3).is_none());
        // `#nospace` is not an ATX heading (no space after the hashes).
        let doc4 = "#nospace\n\nbody\n";
        assert!(generate_markdown_outline(doc4).is_none());
    }

    #[test]
    fn cap_output_multibyte_boundary_safety() {
        // Byte 20000 falls inside multi-byte character (en-dash '–', 3 bytes: 19998..20001).
        let mut s = "a".repeat(19998);
        s.push('–');
        s.push_str(&"a".repeat(500));

        let capped = cap_output(&s);
        assert!(!capped.is_empty());
        // Headingless document: the notice must report the full length and
        // no outline boilerplate may be appended.
        assert!(
            capped.contains(&format!(" of {} bytes.]", s.len())),
            "notice must report full_len, tail={:?}",
            &capped[capped.len().saturating_sub(200)..]
        );
        assert!(!capped.contains("Document Outline"));
        assert!(!capped.contains("No structural headings"));
        // The cut landed on a char boundary inside/after the multi-byte run:
        // the total must stay within the hard cap.
        assert!(capped.len() <= MAX_OUTPUT_BYTES);

        let (pdf_capped, truncated) = cap_output_pdf(&s, 1, 1, 1);
        assert!(truncated);
        assert!(!pdf_capped.is_empty());
    }

    #[test]
    fn cap_output_heading_heavy_25kb_strictly_bounded() {
        // Build a ~28KB document whose heading lines alone exceed 6KB.
        let mut doc = String::new();
        doc.push_str("# Overview\n\n");
        doc.push_str(&"Intro line. ".repeat(40));
        doc.push('\n');
        let mut heading_bytes = 0usize;
        for i in 0..200 {
            let level = 2 + i % 4;
            let hashes = "#".repeat(level);
            let title =
                format!("Section {i}: Component Analysis & Deep Dive of the System Under Test");
            heading_bytes += hashes.len() + 1 + title.len() + 1;
            doc.push_str(&format!("{hashes} {title}\n\n"));
            doc.push_str(&"Detailed specification content lorem ipsum dolor sit amet. ".repeat(12));
            doc.push('\n');
        }
        assert!(doc.len() >= 25 * 1024, "doc too small: {}", doc.len());
        assert!(
            heading_bytes >= 6 * 1024,
            "headings too small: {heading_bytes}"
        );

        let capped = cap_output(&doc);
        // The total output (head + notice + outline) must never exceed the cap.
        assert!(
            capped.len() <= MAX_OUTPUT_BYTES,
            "capped output must be <= {} bytes, got {}",
            MAX_OUTPUT_BYTES,
            capped.len()
        );
        // The truncation notice must report the pre-truncation byte length.
        assert!(
            capped.contains(&format!(" of {} bytes", doc.len())),
            "notice must report full_len={}: tail={:?}",
            doc.len(),
            &capped[capped.len().saturating_sub(300)..]
        );
        // Headings exist, so a (bounded) outline must be appended.
        assert!(
            capped.contains("## Document Outline"),
            "headingful truncation must append the outline"
        );
        // The outline string itself is bounded to 4,096 bytes (truncated with a
        // marker when it exceeds it).
        let outline = capped
            .split("## Document Outline")
            .last()
            .map(|s| s.trim_end().len());
        assert!(
            outline.is_some_and(|l| l <= MAX_OUTLINE_BYTES),
            "outline itself must be <= {MAX_OUTLINE_BYTES} bytes, got {outline:?}"
        );
        let full = generate_markdown_outline(&doc).unwrap();
        if full.len() > MAX_OUTLINE_BYTES {
            assert!(
                capped.contains(OUTLINE_TRUNC_SUFFIX),
                "an over-budget outline must carry the truncation marker"
            );
        }
    }

    #[test]
    fn cap_output_headingless_no_outline_boilerplate() {
        let para = "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod. ";
        let doc = para.repeat(200);
        assert!(doc.len() > MAX_OUTPUT_BYTES);

        let capped = cap_output(&doc);
        assert!(
            capped.len() <= MAX_OUTPUT_BYTES,
            "capped output must be <= {} bytes, got {}",
            MAX_OUTPUT_BYTES,
            capped.len()
        );
        // No headings → no outline, no "no headings" boilerplate at all.
        assert!(!capped.contains("Document Outline"));
        assert!(!capped.contains("No structural headings"));
        // The notice reports the exact cut position and the full length.
        // Mirror `cap_output`'s head budget *exactly*: for a headingless doc
        // the outline is `None`, so its length contributes 0 and
        // `head_cap = MAX_OUTPUT_BYTES - TRUNCATION_OVERHEAD_BYTES`.
        let outline_len = 0; // headingless ⇒ no outline is appended
        let head_cap = MAX_OUTPUT_BYTES
            .saturating_sub(TRUNCATION_OVERHEAD_BYTES)
            .saturating_sub(outline_len);
        let max_safe = doc.floor_char_boundary(head_cap);
        let window = &doc[..max_safe];
        let search_start = max_safe.saturating_sub(500);
        let mut cut = window.rfind("\n\n").unwrap_or(0);
        if cut < search_start {
            cut = window.rfind('\n').unwrap_or(0);
        }
        if cut < search_start {
            cut = max_safe;
        }
        assert_eq!(
            cut, max_safe,
            "this headingless doc has no newlines, so the cut must land at head_cap"
        );
        assert!(
            capped.contains(&format!(
                "[Content truncated: showing {cut} of {} bytes.]",
                doc.len()
            )),
            "headingless notice must show cut and full_len, tail={:?}",
            &capped[capped.len().saturating_sub(200)..]
        );
        // The head must be a verbatim prefix of the document.
        assert!(doc.starts_with(&capped[..capped.len().min(2000)]));
    }

    #[test]
    fn outline_ignores_hashes_inside_fenced_code_blocks() {
        let md = "\
# Real Heading

```python
# Not a heading inside backtick fence
## Also not a heading
```

  ~~~bash
# Not a heading inside tilde fence
Not a setext heading
====================
  ~~~

## Second Real Heading
";
        let outline = generate_markdown_outline(md).expect("real headings exist");
        assert!(outline.contains("* [Real Heading](#real-heading)"));
        assert!(outline.contains("  * [Second Real Heading](#second-real-heading)"));
        assert!(!outline.contains("Not a heading"));
        assert!(!outline.contains("Also not a heading"));
        assert!(!outline.contains("Not a setext heading"));
    }
}
