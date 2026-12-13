# Security

Keep the API, dashboard and inference server on `127.0.0.1`, which is their default bind address. The API has no authentication. It is meant for a single local user, not a network deployment. Prompt text, imported datasets and model output are never executed as code.

Before inference, the adapter checks the loaded model path through llama.cpp's `/props` endpoint. A missing or different path is rejected. MindTrace only stops server processes it started itself. Startup output is kept in a bounded in-memory log tail.

Put machine-specific paths in the ignored `.env` file. `.env.example` shows an example configuration; it does not define application defaults.

## API checks

The general request-body limit is 1 MiB; dataset validation and import allow 5 MiB. Host checks apply to reads and writes and reject non-loopback names to limit DNS-rebinding attacks. When a write includes an Origin header, its scheme, host and port must match the request, and the host must be a loopback address or `localhost`.

Responses and structured errors include a request ID. Persistent idempotency keys prevent repeated submissions from creating duplicate experiments. These checks do not make public exposure safe or replace authentication.

## Model files

Discovery resolves file paths and skips targets outside the configured model roots, including symlinks that escape those directories. It checks fingerprints again before execution. Model roots and files must still be trusted: a local attacker who can change them between discovery and opening is outside this protection.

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
