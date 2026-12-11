# Worker lifecycle

`uv run mindtrace worker start` continuously polls queued, running, pausing
and cancelling experiments. The worker claims tasks transactionally from
SQLite, uses a singleton worker lease to serialize inference by default, and
performs one task at a time. HTTP submission never runs inference inline.

```mermaid
sequenceDiagram
  participant Dashboard
  participant API
  participant DB as SQLite queue
  participant Worker
  participant Runtime as llama.cpp
  Dashboard->>API: POST /api/v1/experiments + Idempotency-Key
  API->>DB: persist experiment, task plan and idempotency fingerprint
  API-->>Dashboard: queued experiment ID
  loop until interrupted
    Worker->>DB: find runnable experiments
    Worker->>DB: claim task and renew singleton/task leases
    Worker->>Runtime: verify model identity and infer
    Worker->>DB: persist response, evaluate and update task state
  end
```

Stopping the worker releases active runtime resources. A task whose lease
expires is recovered by the queue and follows its configured bounded retry
policy; a completed inference response is reused for evaluation retries.
Exactly-once inference is not guaranteed. The API's `worker_active` status
reflects an active unexpired worker lease, which is held while a task is being
processed and may be absent while the worker is polling an empty queue.

Pause and cancellation are cooperative. An already-running inference request
can finish before a cancellation is reflected in the final task state. Resume
requeues eligible work without changing the saved experiment specification.

Each `ExperimentWorker` instance generates a unique lease owner even when a
caller supplies the same human-readable worker label. A worker instance rejects
concurrent calls to `run`, and an expired owner's writes are fenced after
another worker reclaims the task. The queue records the owner for each new attempt and rejects reuse of that
owner for another attempt on the same task. The migration recovers the owner
of a currently assigned legacy task, but earlier unrecorded owners remain
unknown; low-level callers must still use a fresh unique owner for every claim.
Owner IDs are bearer identifiers, so simultaneous callers sharing a live ID
are not distinguishable at the low-level interface. Recovery and replay reject unknown or incompatible recorded
methodology versions.
