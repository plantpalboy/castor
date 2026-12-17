# Export Classification Note

Castor's cryptographic functionality relies exclusively on publicly available,
open-source cryptography libraries:

- **rustls** — pure-Rust TLS 1.2/1.3 implementation (ISC / Apache-2.0 / BSD-3-Clause / MIT-0 style OSS licenses)
- **aws-lc-rs** — Rust bindings to AWS-LC, the open-source FIPS-validated fork of BoringSSL (Apache-2.0)
- **ring** — safe, fast, tested cryptographic primitives (ISC license)
- **schannel** — Rust bindings to the Windows native SChannel TLS stack (MIT)

These are standard, widely published TLS/crypto libraries distributed as
open-source software. They are **not ITAR-controlled defense articles** and
are generally eligible for export as mass-market / open-source cryptographic
software (see US ECCN 5D992.c / 5E992.c-type mass-market treatment for
published open-source cryptography).

Nothing in this document constitutes legal or export-control advice.
Organizations with specific compliance requirements should consult qualified
counsel.