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
