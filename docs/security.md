# Security

The API, dashboard and inference runtime bind to `127.0.0.1` by default.
Prompt text, uploaded datasets and model output are treated as untrusted data
and are never executed. MindTrace is a single-user local application; the API
does not implement authentication. Do not expose it on a network. The API accepts only loopback Host headers,
including for reads, to limit browser DNS-rebinding attacks.

Before inference, MindTrace verifies the loaded model path through llama.cpp's
`/props` endpoint. A missing or mismatched identity is rejected. External
runtime processes are never terminated; only a server subprocess started by
MindTrace is shut down by the adapter. Startup output is retained only in a
bounded in-memory log tail.

Machine-specific paths belong in the ignored `.env` file. The committed
`.env.example` is illustrative configuration, not an application default.

The API enforces a 1 MiB general request-body limit and a 5 MiB limit for
dataset validate/import endpoints, rejects cross-origin writes when an Origin
header is supplied unless its scheme, host and port match the request and its
host is a loopback address or `localhost`, and attaches a request ID to
responses and structured errors. Host validation also rejects attacker-controlled names on read requests. Persistent idempotency keys prevent
duplicate experiment creation on client retries. These controls do not replace
authentication or a network boundary.

Model discovery resolves candidate paths and skips files whose resolved targets
are outside the configured model roots, including symlink escapes. Model roots
and their contents remain trusted local configuration: discovery and later
opening are separate operations, so this is not a defense against a local
attacker who can change those files concurrently. Model fingerprints are
checked again before execution.

## Dependency advisory review

On 2026-12-13, `pip-audit` checked the pinned dependency export including
production, development and optional CUDA Python dependencies and reported no
known vulnerabilities. This result is time-specific and does not cover native
llama.cpp executables or model files.

On 2026-12-12, an audit of the locked production, development and optional CUDA
Python dependencies found PYSEC-2026-1845 in the then-locked pytest 8.4.2;
pytest was upgraded to 9.2.0 and the repeat scan reported no known advisories.
This scan does not establish the security of separately installed native
binaries. The local CPU llama.cpp source checkout identified commit
`64812a72bed8cc8b4c7430771c0d69cac7f813ad`; the CUDA runtime reported a different
build identifier. Upstream publishes high and critical advisories, including
GGUF parsing and RPC issues. The custom `b1-...` build identifiers do not map
unambiguously to the advisory version ranges, so the patch status of each
native binary has not been established. Treat GGUFs as trusted inputs, keep
services on loopback, and do not expose or use the RPC backend. Consult the
[upstream security advisories](https://github.com/ggml-org/llama.cpp/security/advisories)
and verify native build provenance and patches before relying on untrusted models.

## Local native build provenance (2026-12-12)

The CPU build reports source revision `64812a72bed8cc8b4c7430771c0d69cac7f813ad`;
the source checkout is shallow and its CMake cache reports Release,
`GGML_CUDA=OFF`, and `GGML_RPC=OFF`. The CUDA bundle's `VERSION.txt` reports
revision `1579b02545274244eb159d204218d8dfab37baf0`, CUDA 12.8.1 and a
2026-12-05 build date; its complete CMake configuration and signed build
attestation were not available. GitHub's source comparisons show both reported
revisions descend from tag `b8146` (the stated fixed tag for
[GHSA-3p4r-fq3f-q74v](https://github.com/ggml-org/llama.cpp/security/advisories/GHSA-3p4r-fq3f-q74v))
and `b7824` (the stated fixed tag for
[GHSA-96jg-mvhq-q7q7](https://github.com/ggml-org/llama.cpp/security/advisories/GHSA-96jg-mvhq-q7q7)).
This establishes reported source ancestry, not that the installed executables
were built without modification from those sources. The reviewed
[RPC advisory](https://github.com/ggml-org/llama.cpp/security/advisories/GHSA-j8rj-fmpv-wcxw)
does not provide a fixed version; the CPU build has RPC disabled, while the
CUDA bundle's RPC compile configuration is unverified. Keep RPC disabled and
continue to treat native binaries and model files as trusted local inputs.
