import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { download, post, request } from "../api";
import type {
  Analysis,
  Experiment,
  Model,
  Page,
  Submission,
  Task,
} from "../types";
import {
  date,
  Empty,
  ErrorNotice,
  human,
  Loading,
  Pager,
  pct,
  Status,
  terminal,
} from "./ui";
const eventLabels: Record<string, string> = {
  "experiment.validated": "Settings checked",
  "experiment.queued": "Run added to the queue",
  "experiment.paused": "Run paused",
  "experiment.pause_requested": "Pause requested",
  "experiment.cancel_requested": "Cancellation requested",
  "experiment.resumed": "Run resumed",
  "experiment.time_budget_exceeded": "Time limit reached",
  "experiment.completed": "Run finished",
  "worker.capacity": "Worker checked how many tasks it can run",
  "task.claimed": "Worker picked up a question",
  "task.running": "Model started answering",
  "task.succeeded": "Response saved",
  "task.failed": "Response failed",
  "task.cancelled": "Question cancelled",
};

export function Results({
  id,
  models,
  chooseRun,
}: {
  id: string;
  models: Model[];
  chooseRun: (id: string) => void;
}) {
  const client = useQueryClient();
  const base = `/experiments/${encodeURIComponent(id)}`;
  const [confirmCancel, setConfirmCancel] = useState(false);
  const [offset, setOffset] = useState(0);
  const [outcome, setOutcome] = useState("");
  const [model, setModel] = useState("");
  const [analysisOpen, setAnalysisOpen] = useState(false);
  const [manifestOpen, setManifestOpen] = useState(false);
  const [activityOpen, setActivityOpen] = useState(false);
  const replayKey = useRef(crypto.randomUUID());
  const runQuery = useQuery({
    queryKey: ["experiment", id],
    queryFn: ({ signal }) => request<Experiment>(base, { signal }),
    refetchInterval: (q) =>
      q.state.data && terminal(q.state.data.state) ? false : 1000,
  });
  const run = runQuery.data;
  const finished = !!run && terminal(run.state);
  useEffect(() => {
    if (finished)
      for (const key of ["results", "analysis", "events", "experiments"])
        void client.invalidateQueries({
          queryKey: key === "experiments" ? [key] : [key, id],
        });
  }, [finished, id, client]);
  const results = useQuery({
    queryKey: ["results", id, offset, outcome, model],
    queryFn: ({ signal }) =>
      request<Page<Task>>(
        `${base}/results?offset=${offset}&limit=6${outcome ? `&outcome=${outcome}` : ""}${model ? `&model_id=${encodeURIComponent(model)}` : ""}`,
        { signal },
      ),
    enabled: !!run,
    refetchInterval: run && !terminal(run.state) ? 2000 : false,
  });
  const stats = useQuery({
    queryKey: ["analysis", id],
    queryFn: ({ signal }) =>
      request<Analysis>(`${base}/statistics`, { signal }),
    enabled: !!run && analysisOpen,
    refetchInterval: run && !terminal(run.state) ? 5000 : false,
  });
  const manifest = useQuery({
    queryKey: ["manifest", id],
    queryFn: ({ signal }) =>
      request<Record<string, unknown>>(`${base}/manifest`, { signal }),
    enabled: !!run && terminal(run.state) && manifestOpen,
  });
  const events = useQuery({
    queryKey: ["events", id],
    queryFn: ({ signal }) =>
      request<Page<{ event_type: string; occurred_at: string }>>(
        `${base}/events?limit=20`,
        { signal },
      ),
    enabled: !!run && activityOpen,
    refetchInterval: run && !terminal(run.state) ? 5000 : false,
  });
  const refresh = async () => {
    for (const key of [
      ["experiment", id],
      ["experiments"],
      ["results", id],
      ["analysis", id],
      ["events", id],
    ])
      await client.invalidateQueries({ queryKey: key });
  };
  const lifecycle = useMutation({
    mutationFn: (action: string) =>
      post<{ note: string | null }>(`${base}/${action}`),
    onSuccess: async () => {
      setConfirmCancel(false);
      await refresh();
    },
  });
  const replay = useMutation({
    mutationFn: () =>
      post<Submission>(`${base}/replay`, undefined, replayKey.current),
    onSuccess: () => client.invalidateQueries({ queryKey: ["experiments"] }),
  });
  const exporting = useMutation({
    mutationFn: (format: string) =>
      download(
        `${base}/export?format=${format}`,
        `mindtrace-${id}.${format === "markdown" ? "md" : format}`,
      ),
  });
  const modelName = (key: string) =>
    models.find((m) => m.id === key)?.filename || key;
  if (runQuery.isPending) return <Loading label="Opening experiment…" />;
  if (!run || runQuery.isError)
    return (
      <ErrorNotice
        error={runQuery.error}
        retry={() => void runQuery.refetch()}
      />
    );
  return (
    <div className="run-content">
      <div className="run-heading">
        <div>
          <h3>{run.name}</h3>
          <small>
            {date(run.created_at)} ·{" "}
            {Math.round(run.progress * run.planned_tasks)} of{" "}
            {run.planned_tasks} tasks finished
          </small>
        </div>
        <Status state={run.state} />
        <button
          className="button secondary small"
          aria-label="Refresh experiment"
          onClick={() => void refresh()}
        >
          Refresh
        </button>
      </div>
      {!terminal(run.state) && (
        <div className="run-progress">
          <div
            className="pixel-track"
            role="progressbar"
            aria-label="Experiment progress"
            aria-valuemin={0}
            aria-valuemax={run.planned_tasks}
            aria-valuenow={Math.round(run.progress * run.planned_tasks)}
          >
            <div
              className="pixel-fill"
              style={{ width: run.progress * 100 + "%" }}
            />
          </div>
          <strong aria-live="polite">{Math.floor(run.progress * 100)}%</strong>
        </div>
      )}
      <div className="run-state-row">
        <div className="state-counts">
          {run.state !== "completed" &&
            Object.entries(run.task_states).map(([state, count]) => (
              <span key={state}>
                {human(state)} <strong>{count}</strong>
              </span>
            ))}
        </div>
        <div className="actions">
          {["queued", "running"].includes(run.state) && (
            <button
              className="button secondary small"
              disabled={lifecycle.isPending}
              onClick={() => lifecycle.mutate("pause")}
            >
              Pause run
            </button>
          )}
          {run.state === "paused" && (
            <button
              className="button primary small"
              disabled={lifecycle.isPending}
              onClick={() => lifecycle.mutate("resume")}
            >
              Resume run
            </button>
          )}
          {!terminal(run.state) && run.state !== "cancelling" && (
            <button
              className="button subtle small danger"
              disabled={lifecycle.isPending}
              onClick={() => setConfirmCancel(true)}
            >
              Cancel run
            </button>
          )}
        </div>
      </div>
      {run.state === "queued" && (
        <p className="field-hint">Waiting for a worker.</p>
      )}
      <ErrorNotice error={lifecycle.error || replay.error || exporting.error} />
      {lifecycle.isSuccess && lifecycle.data.note && (
        <p role="status" className="notice">
          {lifecycle.data.note}
        </p>
      )}
      {confirmCancel && (
        <div className="notice warning" role="alert">
          <div>
            <strong>Cancel this experiment?</strong>
            <p>
              Saved results are kept. An active request may finish before
              cancellation takes effect.
            </p>
            <div className="actions">
              <button
                className="button danger-button small"
                disabled={lifecycle.isPending}
                onClick={() => lifecycle.mutate("cancel")}
              >
                {lifecycle.isPending ? "Cancelling…" : "Yes, cancel run"}
              </button>
              <button
                className="button secondary small"
                disabled={lifecycle.isPending}
                onClick={() => setConfirmCancel(false)}
              >
                Keep running
              </button>
            </div>
          </div>
        </div>
      )}
      {run.parallel_limit != null && (
        <details className="capacity">
          <summary>Run details</summary>Up to {run.parallel_limit} at once.{" "}
          {run.scheduling_reason}
        </details>
      )}
      <div className="answers-heading">
        <h3>Answers</h3>
        <div className="answer-filters">
          <label>
            Outcome
            <select
              value={outcome}
              onChange={(e) => {
                setOutcome(e.target.value);
                setOffset(0);
              }}
            >
              <option value="">All outcomes</option>
              {[
                "correct",
                "incorrect",
                "ambiguous",
                "unparseable",
                "unsupported",
              ].map((s) => (
                <option key={s} value={s}>
                  {human(s)}
                </option>
              ))}
            </select>
          </label>
          <label>
            Model
            <select
              value={model}
              onChange={(e) => {
                setModel(e.target.value);
                setOffset(0);
              }}
            >
              <option value="">All models</option>
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.filename}
                </option>
              ))}
            </select>
          </label>
        </div>
      </div>
      <ErrorNotice error={results.error} retry={() => void results.refetch()} />
      {results.isPending ? (
        <Loading label="Loading responses…" />
      ) : !results.isError && !results.data?.items.length ? (
        <Empty title="No answers in this view">
          Change the filters, or wait for the worker to save a response.
        </Empty>
      ) : (
        <div className="responses">
          {results.data?.items.map((t) => (
            <details className="response" key={t.task_id}>
              <summary>
                <span className="question-number">
                  {String(t.ordinal + 1).padStart(2, "0")}
                </span>
                <div>
                  <strong>
                    {t.executed_prompt.length > 90
                      ? `${t.executed_prompt.slice(0, 90)}…`
                      : t.executed_prompt}
                  </strong>
                  <small>
                    {modelName(t.model_id)} · {human(t.strategy)}
                  </small>
                </div>
                <Status state={t.outcome || t.state} />
              </summary>
              <div className="response-body">
                <span className="caption">QUESTION SENT TO THE MODEL</span>
                <p className="prompt-text">{t.executed_prompt}</p>
                {t.executed_prompt !== t.original_prompt && (
                  <details>
                    <summary>Original question</summary>
                    <p className="prompt-text">{t.original_prompt}</p>
                  </details>
                )}
                <div className="answer-grid">
                  <div>
                    <span className="caption">EXPECTED ANSWER</span>
                    <p>
                      {t.expected_answer ??
                        (t.accepted_answers.length
                          ? t.accepted_answers.join(", ")
                          : "See evaluator criteria")}
                    </p>
                  </div>
                  <div>
                    <span className="caption">MODEL RESPONSE</span>
                    <p>
                      {t.response == null
                        ? "No response saved yet."
                        : t.response.trim()
                          ? t.response
                          : "The model returned no final answer."}
                    </p>
                    {t.response != null && !t.response.trim() && (
                      <p className="field-hint">
                        Reasoning models can spend the entire token budget
                        thinking. Increase Answer length (tokens) in Settings
                        for a new run. The saved result is unchanged.
                      </p>
                    )}
                  </div>
                </div>
                {t.error_message && (
                  <div className="notice error">{t.error_message}</div>
                )}
                <details className="advanced">
                  <summary>Evaluation details</summary>
                  <p>
                    Seed: {t.seed} · Repetition: {t.repetition} · Duration:{" "}
                    {t.duration_seconds == null
                      ? "Not available"
                      : `${t.duration_seconds.toFixed(2)} s`}
                  </p>
                  <p>Extracted answer: {t.extracted_answer ?? "None"}</p>
                  <pre>
                    {JSON.stringify(
                      { evidence: t.evidence, details: t.details },
                      null,
                      2,
                    )}
                  </pre>
                </details>
              </div>
            </details>
          ))}
        </div>
      )}
      <Pager
        offset={offset}
        total={results.data?.total || 0}
        size={6}
        onChange={setOffset}
      />
      <details
        className="result-section"
        onToggle={(e) => setAnalysisOpen(e.currentTarget.open)}
      >
        <summary>Model scores</summary>
        <p className="field-hint">
          Only clear right or wrong answers count toward accuracy. A few answers
          can’t establish a trend.
        </p>
        <ErrorNotice error={stats.error} retry={() => void stats.refetch()} />
        {stats.isPending ? (
          <Loading />
        ) : (
          stats.data && (
            <>
              <div className="analysis-rows">
                {Object.entries(stats.data.groups).map(([key, g]) => {
                  const [mid, category, ...strategy] = key.split("/");
                  return (
                    <div className="analysis-row" key={key}>
                      <div className="analysis-label">
                        <strong>{modelName(mid)}</strong>
                        <small>
                          {human(category || "")} · {human(strategy.join("/"))}
                          {!g.meaning_preserving && " · Changes meaning"}
                        </small>
                      </div>
                      <div className="score">
                        <strong>
                          {g.correct + g.incorrect
                            ? `${g.correct} of ${g.correct + g.incorrect} scored answers correct`
                            : "No answers scored"}
                        </strong>
                        {g.ambiguous > 0 && <span>{g.ambiguous} unclear</span>}
                        {g.unparseable > 0 && (
                          <span>{g.unparseable} with no readable answer</span>
                        )}
                        {g.unsupported > 0 && (
                          <span>{g.unsupported} unsupported</span>
                        )}
                        {g.errors > 0 && <span>Errors · {g.errors}</span>}
                        <details>
                          <summary>Score details</summary>
                          <p>
                            {g.correct} correct · {g.incorrect} incorrect
                          </p>
                          <p>Accuracy · {pct(g.accuracy)}</p>
                          <p>
                            Coverage · {g.evaluated} of {g.planned} checked (
                            {pct(g.coverage)}), including answers without a
                            score.
                          </p>
                          {g.accuracy_ci_lower != null &&
                            g.accuracy_ci_upper != null && (
                              <p>
                                95% confidence interval ·{" "}
                                {pct(g.accuracy_ci_lower)}–
                                {pct(g.accuracy_ci_upper)}
                              </p>
                            )}
                        </details>
                      </div>
                    </div>
                  );
                })}
              </div>
              {!Object.keys(stats.data.groups).length && (
                <p>No evaluated results yet.</p>
              )}
              {stats.data.model_comparisons.length > 0 && (
                <details className="advanced">
                  <summary>Compare models on shared questions</summary>
                  <div className="table-wrap">
                    <table>
                      <thead>
                        <tr>
                          <th>Models / variation</th>
                          <th>Matched questions</th>
                          <th>Accuracy A / B</th>
                          <th>B − A</th>
                          <th>Adjusted p-value</th>
                        </tr>
                      </thead>
                      <tbody>
                        {stats.data.model_comparisons.map((c, i) => (
                          <tr key={i}>
                            <td>
                              {modelName(c.model_a)} / {modelName(c.model_b)}
                              <small>
                                {human(c.category)} · {human(c.strategy)}
                              </small>
                            </td>
                            <td>
                              {c.matched_cases}
                              <small>{c.matched_pairs} pairs</small>
                            </td>
                            <td>
                              {pct(c.model_a_accuracy)} /{" "}
                              {pct(c.model_b_accuracy)}
                            </td>
                            <td>
                              {c.accuracy_delta == null
                                ? "Not available"
                                : `${(c.accuracy_delta * 100).toFixed(1)} pp`}
                            </td>
                            <td>
                              {c.holm_adjusted_p_value == null
                                ? "Not available"
                                : c.holm_adjusted_p_value.toFixed(4)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </details>
              )}
              <details className="advanced">
                <summary>Full statistics and prompt comparisons</summary>
                <pre>{JSON.stringify(stats.data, null, 2)}</pre>
              </details>
            </>
          )
        )}
      </details>
      <details className="result-section">
        <summary>Downloads & replay </summary>
        <p className="field-hint">Saved results, including incomplete tasks.</p>
        <div className="actions download-actions">
          {["json", "csv", "markdown"].map((format) => (
            <button
              key={format}
              className="button secondary small"
              disabled={exporting.isPending}
              onClick={() => exporting.mutate(format)}
            >
              {exporting.isPending && exporting.variables === format
                ? "Preparing…"
                : `Download ${format.toUpperCase()}`}
            </button>
          ))}
        </div>
        <div className="replay-row">
          <div>
            <h3>Replay</h3>
            <p>Queues a separate run after checking saved inputs.</p>
          </div>
          <button
            className="button primary small"
            disabled={
              !terminal(run.state) || replay.isPending || replay.isSuccess
            }
            onClick={() => replay.mutate()}
          >
            {replay.isPending ? "Checking…" : "Replay experiment"}
          </button>
        </div>
        {!terminal(run.state) && (
          <small>Replay becomes available after the run finishes.</small>
        )}
        {replay.isSuccess && (
          <p role="status" className="notice success">
            Replay queued.
            <button
              className="text-button"
              onClick={() => chooseRun(replay.data.experiment_id)}
            >
              Show the new run
            </button>
          </p>
        )}
        <details
          className="advanced"
          onToggle={(e) => setManifestOpen(e.currentTarget.open)}
        >
          <summary>Saved manifest</summary>
          {!terminal(run.state) ? (
            <p className="field-hint">Available when the run finishes.</p>
          ) : (
            <>
              <ErrorNotice
                error={manifest.error}
                retry={() => void manifest.refetch()}
              />
              {manifest.isPending ? (
                <Loading />
              ) : (
                <pre>{JSON.stringify(manifest.data, null, 2)}</pre>
              )}
            </>
          )}
        </details>
      </details>
      <details
        className="result-section"
        onToggle={(e) => setActivityOpen(e.currentTarget.open)}
      >
        <summary>Run timeline</summary>
        <ErrorNotice error={events.error} />
        {events.isPending ? (
          <Loading />
        ) : events.data?.items.length ? (
          <>
            <p className="field-hint">
              Newest first · Showing {events.data.items.length} of{" "}
              {events.data.total} events
            </p>
            <ol className="activity-list">
              {[...events.data.items]
                .sort(
                  (a, b) =>
                    Date.parse(b.occurred_at) - Date.parse(a.occurred_at),
                )
                .map((e, i) => (
                  <li key={i}>
                    <span>
                      {eventLabels[e.event_type] ??
                        human(e.event_type.replaceAll(".", " "))}
                    </span>
                    <small>{date(e.occurred_at)}</small>
                  </li>
                ))}
            </ol>
          </>
        ) : (
          <p className="field-hint">No events recorded yet.</p>
        )}
      </details>
    </div>
  );
}
