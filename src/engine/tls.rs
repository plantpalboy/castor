//! TLS client construction that survives cert-less environments.
//!
//! `reqwest` 0.13's `rustls` feature verifies server certificates through
//! `rustls-platform-verifier`, which loads the OS trust store at
//! `ClientBuilder::build()` time and **fails the build outright** when the
//! store is empty. Bare Linux containers (plain `ubuntu:24.04`,
//! Terminal-Bench / SWE-rebench images) ship without `ca-certificates`, so a
//! stock `reqwest::Client::builder().build()` panics there with
//! `No CA certificates were loaded from the system`.
//!
//! [`build`] sidesteps that by constructing the rustls `ClientConfig`
//! directly: the root store is seeded from the platform trust store
//! (`rustls-native-certs`, best-effort) and topped up with the compiled-in
//! Mozilla roots (`webpki_roots::TLS_SERVER_ROOTS`). The config
//! is handed to reqwest via [`reqwest::ClientBuilder::tls_backend_preconfigured`],
//! keeping every other reqwest feature (timeouts, proxies, resolvers, user
//! agents) intact. All HTTP clients in the crate go through [`build`] /
//! [`ClientBuilderExt`] so no path can regress into the
//! platform-verifier-only construction.

/// Build a reqwest client whose TLS root store is guaranteed non-empty.
/// `configure` receives the fresh [`reqwest::ClientBuilder`] for timeouts,
/// resolvers, user agents, etc.
///
/// # Panics
///
/// Panics only on programming errors in `configure` or a corrupt compiled-in
/// root bundle — never on an empty system trust store.
pub fn build(
    configure: impl FnOnce(reqwest::ClientBuilder) -> reqwest::ClientBuilder,
) -> reqwest::Client {
    // `with_castor_tls` must come FIRST: reqwest's `tls_backend_rustls()` /
    // other backend setters overwrite `config.tls`, and a later call would
    // silently discard the injected preconfigured backend (which is the
    // whole point — the default rustls backend hard-fails on cert-less
    // hosts via `rustls-platform-verifier`).
    configure(reqwest::ClientBuilder::new().with_castor_tls())
        .build()
        .expect(
            "reqwest client construction failed after TLS config injection; the injected config \
             is always valid, so this is a bug in the client configuration",
        )
}

/// Extension trait so existing `reqwest::Client::builder()` chains opt into
/// the always-buildable TLS backend with one added call.
pub trait ClientBuilderExt {
    /// Swap in the cert-less-safe TLS backend (see the [module docs](self)).
    /// Call before `.build()`.
    fn with_castor_tls(self) -> reqwest::ClientBuilder;
}

impl ClientBuilderExt for reqwest::ClientBuilder {
    fn with_castor_tls(self) -> reqwest::ClientBuilder {
        self.tls_backend_preconfigured(tls_config())
    }
}

/// A rustls `ClientConfig` whose root store is never empty: the platform
/// trust store (best-effort) plus the compiled-in Mozilla roots.
fn tls_config() -> rustls::ClientConfig {
    let mut roots = rustls::RootCertStore::empty();
    // Platform roots first, best-effort: on hosts with `ca-certificates`
    // installed this adds OS-managed roots (corporate CAs, etc.); on bare
    // containers it silently contributes nothing. `load_native_certs` is
    // infallible — partial failures arrive in `errors` and are ignored.
    let native = rustls_native_certs::load_native_certs();
    for cert in native.certs {
        let _ = roots.add(cert);
    }
    // Compiled-in Mozilla bundle: `webpki_roots` trust anchors are directly
    // loadable into a rustls root store.
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    debug_assert!(!roots.is_empty(), "TLS root store must never be empty");
    // Pin the process-default crypto provider to the same aws-lc-rs stack
    // this crate's `rustls` dependency enables. Without this, a future
    // dependency that flips rustls to its `ring` provider would make
    // `ClientConfig::builder()` (which resolves the *process default*
    // provider) ambiguous or mismatched; installing first makes the
    // provider choice deterministic and identical to reqwest's own.
    let _ = rustls::crypto::CryptoProvider::install_default(
        rustls::crypto::aws_lc_rs::default_provider(),
    );
    rustls::ClientConfig::builder()
        .with_root_certificates(roots)
        .with_no_client_auth()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tls_config_root_store_is_never_empty() {
        // The regression this module exists for: on a host (or container)
        // with no system CA certificates the root store must still be
        // populated, and `ClientConfig` construction must succeed. The store
        // is not introspectable after the fact, so a successful construction
        // *is* the assertion: an empty store would have tripped the
        // `debug_assert` above (and the bundle-parse `expect`).
        let _config = tls_config();
    }

    #[test]
    fn build_produces_a_client_even_without_system_certs() {
        // Constructing through the full reqwest pipeline must not panic even
        // when the platform store contributes nothing (it does on bare
        // containers; here we only assert the construction path is safe).
        let client = build(|b| b.user_agent("castor-tls-test"));
        drop(client);
    }
}
