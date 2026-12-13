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

## Experiment states

The following diagram shows the main paths used by the current repository and
worker. Creating through the CLI starts at `validated`; API submission also
queues the plan. The domain defines additional defensive transitions, including
`failed`, in [the state rules](../src/mindtrace/domain/experiments.py).

```mermaid
stateDiagram-v2
    [*] --> validated: persist a valid plan
    validated --> queued: run or API submission
    validated --> cancelled: cancel
    queued --> running: claim work
    queued --> paused: pause before claim
    queued --> cancelled: cancel before claim
    running --> pausing: request pause
    pausing --> paused: no active tasks
    paused --> queued: compatible resume
    running --> cancelling: request cancel
    pausing --> cancelling: request cancel
    paused --> cancelling: request cancel
    cancelling --> cancelled: no active tasks
    running --> completed: tasks succeeded
    running --> completed_with_errors: terminal task errors
    queued --> completed: terminal tasks recovered
    queued --> completed_with_errors: terminal errors recovered
```

The state `completed` describes execution, not model accuracy. A task with an
incorrect answer can still be `succeeded` because inference and evaluation
completed successfully.

## Task states and response reuse

```mermaid
stateDiagram-v2
    [*] --> pending
    pending --> claimed: eligible task and lease acquired
    claimed --> running: new inference needed
    claimed --> evaluating: saved response exists
    running --> evaluating: response committed
    evaluating --> succeeded: outcome committed
    running --> retryable_failure: retry allowed
    evaluating --> retryable_failure: retry allowed
    claimed --> retryable_failure: recover expired attempt
    retryable_failure --> claimed: eligible after backoff
    retryable_failure --> permanent_failure: attempt limit exhausted
    running --> permanent_failure: no retries remain
    evaluating --> permanent_failure: no retries remain
    pending --> cancelled: cancel pending work
    claimed --> cancelled: cancellation checkpoint
```

This diagram shows the normal execution and recovery paths. The domain also
allows defensive failure/cancellation transitions from active states. Recovery
can require another inference if the earlier response never reached durable
storage.

## Lease and interruption recovery

```mermaid
flowchart TD
    Poll[Poll runnable experiments] --> Lease{Can acquire singleton lease?}
    Lease -->|no| Wait[Return or poll later]
    Lease -->|yes| Recover[Recover expired task attempts]
    Recover --> Eligible{Eligible task within attempt limit?}
    Eligible -->|no| Refresh[Refresh paused or terminal state]
    Eligible -->|yes| Claim[Claim with a fresh owner ID]
    Claim --> Heartbeat[Renew task and worker leases during execution]
    Heartbeat --> Saved{Response already persisted?}
    Saved -->|yes| Evaluate[Retry evaluation from saved response]
    Saved -->|no| Infer[Verify inputs and run inference]
    Infer --> Persist[Commit response and runtime record]
    Persist --> Evaluate
    Evaluate --> Finish[Commit outcome under current owner]
    Infer -. process interrupted .-> Expire[Lease eventually expires]
    Evaluate -. process interrupted .-> Expire
    Expire --> Recover
    Finish --> Poll
```

The singleton prevents normal workers from starting concurrent inference.
Owner checks fence stale database writes, but do not retroactively undo native
inference already performed. Unexpected task errors are recorded and may also
surface to the worker caller; supervision of the foreground worker is outside
the application.
