import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { allItems, datasetCases, post } from "./api";
import type {
  Dataset,
  Experiment,
  Model,
  Plan,
  PlanRequest,
  Specification,
  Submission,
} from "./types";
import { ModelStep, QuestionStep } from "./components/Setup";
import { ExperimentForm } from "./components/ExperimentForm";
import { Results } from "./components/Results";
import { RunHistory } from "./components/RunHistory";
import { ErrorNotice, human, Loading } from "./components/ui";
const initial: Specification = {
  spec_version: 1,
  name: "",
  dataset_id: "",
  dataset_version: "",
  case_ids: [],
  model_ids: [],
  seed: 42,
  repetitions: 1,
  mutations: [],
  generation_configs: [{ max_tokens: 128, temperature: 0, top_p: 1 }],
  context_size: 2048,
  max_inference_count: 100,
};
const names = ["Model", "Questions", "Settings", "Run", "Results"];
export function App() {
  const client = useQueryClient();
  const [draft, setDraft] = useState(initial);
  const [approve, setApprove] = useState(false);
  const [trash, setTrash] = useState(false);
  const [step, setStep] = useState(() =>
    new URLSearchParams(window.location.search).has("experiment") ? 4 : 0,
  );
  const [selected, setSelected] = useState(
    () => new URLSearchParams(window.location.search).get("experiment") || "",
  );
  const [prepared, setPrepared] = useState<{
    request: PlanRequest;
    plan: Plan;
    key: string;
  } | null>(null);
  const models = useQuery({
    queryKey: ["models"],
    queryFn: ({ signal }) => allItems<Model>("/models", signal),
  });
  const datasets = useQuery({
    queryKey: ["datasets"],
    queryFn: ({ signal }) => allItems<Dataset>("/datasets", signal),
  });
  const history = useQuery({
    queryKey: ["experiments", "all"],
    queryFn: ({ signal }) => allItems<Experiment>("/experiments", signal),
    refetchInterval: step === 4 ? 15000 : false,
  });
  const dataset =
    datasets.data?.find(
      (d) =>
        d.dataset_id === draft.dataset_id &&
        d.version === draft.dataset_version,
    ) || datasets.data?.[0];
  const questions = useQuery({
    queryKey: ["dataset", dataset?.dataset_id, dataset?.version],
    queryFn: ({ signal }) =>
      datasetCases(dataset!.dataset_id, dataset!.version, signal),
    enabled: !!dataset && step >= 1,
  });
  const review = useMutation({
    mutationFn: (payload: PlanRequest) =>
      post<Plan>("/experiments/plan", payload),
    onSuccess: (plan, payload) => {
      setPrepared((current) => ({
        request: payload,
        plan,
        key:
          current && JSON.stringify(current.request) === JSON.stringify(payload)
            ? current.key
            : crypto.randomUUID(),
      }));
      setStep(3);
    },
  });
  function chooseRun(id: string) {
    setTrash(false);
    setSelected(id);
    setStep(4);
    const url = new URL(window.location.href);
    url.pathname = "/";
    url.searchParams.set("experiment", id);
    url.hash = "";
    window.history.replaceState(null, "", url);
  }
  const submit = useMutation({
    mutationFn: () =>
      post<Submission>("/experiments", prepared!.request, prepared!.key),
    onSuccess: async (r) => {
      chooseRun(r.experiment_id);
      await client.invalidateQueries({ queryKey: ["experiments"] });
    },
  });
  function change(value: Specification) {
    setDraft(value);
    setPrepared(null);
    review.reset();
    submit.reset();
  }
  const id = selected || history.data?.[0]?.experiment_id || "";
  const busy = review.isPending || submit.isPending;
  const canGo = (n: number) =>
    n === 0 ||
    (n === 1 && draft.model_ids.length > 0) ||
    (n === 2 && draft.model_ids.length > 0 && draft.case_ids.length > 0) ||
    (n === 3 && prepared !== null) ||
    n === 4;
  useEffect(() => {
    document.getElementById("step-title")?.focus();
    window.scrollTo({ top: 0, behavior: "auto" });
  }, [step]);
  return (
    <>
      <a className="skip-link" href="#step-title">
        Skip to content
      </a>
      <header className={`top-dock step-${step}`}>
        <a
          className="brand"
          href="/"
          onClick={(e) => {
            e.preventDefault();
            setStep(0);
          }}
        >
          MindTrace
        </a>
        <nav aria-label="Experiment steps">
          {names.map((name, n) => (
            <button
              key={name}
              disabled={!canGo(n) || busy}
              aria-current={step === n ? "step" : undefined}
              onClick={() => setStep(n)}
            >
              {name}
            </button>
          ))}
        </nav>
      </header>
      <main className={`workspace step-${step}`}>
        <section className="step-card">
          <div className="step-heading">
            <small>STEP {step + 1} OF 5</small>
            <h1 id="step-title" tabIndex={-1}>
              {step === 0
                ? "Choose a model"
                : step === 1
                  ? "Choose questions"
                  : names[step]}
            </h1>
            <p className="pixel-aside">
              {
                [
                  "Pick your brain in a box. No actual brains required.",
                  "Ask the big questions. Or just test its maths.",
                  "A few knobs. Absolutely no rocket licence needed.",
                  "Ready, set, overthink.",
                  "The receipts are in. The models plead innocent.",
                ][step]
              }
            </p>
          </div>
          {step === 0 && (
            <>
              <ModelStep
                models={models.data || []}
                loading={models.isPending}
                error={models.error}
                draft={draft}
                change={change}
              />
              <div className="step-actions">
                <small>
                  {draft.model_ids.length
                    ? `${draft.model_ids.length} selected`
                    : "Select a model to continue."}
                </small>
                <button
                  className="button primary"
                  disabled={!draft.model_ids.length || models.isError}
                  onClick={() => setStep(1)}
                >
                  Next
                </button>
              </div>
            </>
          )}
          {step === 1 && (
            <>
              <QuestionStep
                datasets={datasets.data || []}
                dataset={dataset}
                questions={questions.data}
                loading={datasets.isPending || questions.isPending}
                error={datasets.error || questions.error}
                draft={draft}
                change={change}
              />
              <div className="step-actions">
                <button className="button secondary" onClick={() => setStep(0)}>
                  Back
                </button>
                <button
                  className="button primary"
                  disabled={
                    !draft.case_ids.length ||
                    !questions.data ||
                    questions.isError
                  }
                  onClick={() => setStep(2)}
                >
                  Next
                </button>
              </div>
            </>
          )}
          {step === 2 && (
            <>
              <ErrorNotice error={review.error} />
              <ExperimentForm
                draft={draft}
                change={change}
                approve={approve}
                setApprove={(v) => {
                  setApprove(v);
                  setPrepared(null);
                  review.reset();
                }}
                review={() => {
                  if (dataset)
                    review.mutate({
                      specification: {
                        ...draft,
                        name: draft.name.trim(),
                        dataset_id: dataset.dataset_id,
                        dataset_version: dataset.version,
                      },
                      approve_over_budget: approve,
                    });
                }}
                pending={review.isPending}
                back={() => setStep(1)}
              />
            </>
          )}
          {step === 3 && prepared && (
            <>
              <h2 className="run-name">
                {prepared.request.specification.name}
              </h2>
              <dl className="run-summary">
                <div>
                  <dt>Models</dt>
                  <dd>{prepared.request.specification.model_ids.length}</dd>
                </div>
                <div>
                  <dt>Questions</dt>
                  <dd>{prepared.plan.dataset_case_count}</dd>
                </div>
                <div>
                  <dt>Responses</dt>
                  <dd>{prepared.plan.planned_inference_count}</dd>
                </div>
              </dl>
              <p className="run-note">
                {prepared.plan.estimated_runtime_seconds == null
                  ? "Ready to queue."
                  : `Estimated time: ${Math.ceil(prepared.plan.estimated_runtime_seconds)} seconds.`}
              </p>
              {prepared.plan.over_budget && (
                <p className="notice warning">
                  Budget exceeded.{" "}
                  {prepared.plan.over_budget_approved
                    ? "Override approved."
                    : "Go back and change or approve the budget."}
                </p>
              )}
              {prepared.plan.mutation_skips.length > 0 && (
                <details className="advanced">
                  <summary>
                    {prepared.plan.mutation_skips.length} prompt changes
                    unavailable
                  </summary>
                  <ul>
                    {prepared.plan.mutation_skips.map((s, i) => (
                      <li key={i}>
                        {s.case_id}: {human(s.strategy)} — {s.reason}
                      </li>
                    ))}
                  </ul>
                </details>
              )}
              <details className="advanced">
                <summary>Plan details</summary>
                <pre>
                  {JSON.stringify(
                    {
                      specification: prepared.request.specification,
                      plan: prepared.plan,
                    },
                    null,
                    2,
                  )}
                </pre>
              </details>
              <ErrorNotice error={submit.error} />
              <div className="step-actions">
                <button
                  className="button secondary"
                  disabled={busy}
                  onClick={() => setStep(2)}
                >
                  Back
                </button>
                <button
                  className="button primary"
                  disabled={
                    busy ||
                    (prepared.plan.over_budget &&
                      !prepared.plan.over_budget_approved)
                  }
                  onClick={() => submit.mutate()}
                >
                  {submit.isPending ? "Starting…" : "Start run"}
                </button>
              </div>
            </>
          )}
          {step === 4 && (
            <>
              <ErrorNotice
                error={history.error}
                retry={() => void history.refetch()}
              />
              {history.isPending && !selected ? (
                <Loading />
              ) : (
                <>
                  <RunHistory
                    runs={history.data || []}
                    selected={id}
                    chooseRun={chooseRun}
                    trash={trash}
                    setTrash={setTrash}
                    deleted={(deletedId) => {
                      if (deletedId === id) {
                        setSelected("");
                        const url = new URL(window.location.href);
                        url.searchParams.delete("experiment");
                        window.history.replaceState(null, "", url);
                      }
                    }}
                  />
                  {!trash && id && (
                    <Results
                      key={id}
                      id={id}
                      models={models.data || []}
                      chooseRun={chooseRun}
                    />
                  )}
                </>
              )}
              <div className="step-actions">
                <button
                  className="button secondary"
                  onClick={() => setStep(prepared ? 3 : 0)}
                >
                  {prepared ? "Back" : "Back to setup"}
                </button>
                <button
                  className="button primary"
                  onClick={() => {
                    change({
                      ...initial,
                      name: "",
                      model_ids: [...draft.model_ids],
                    });
                    setStep(0);
                  }}
                >
                  New run
                </button>
              </div>
            </>
          )}
        </section>
        {step !== 4 && (
          <div className="workspace-footer">
            {history.data?.length ? (
              <button className="text-button" onClick={() => setStep(4)}>
                Past runs ({history.data.length})
              </button>
            ) : (
              <span />
            )}
            <details className="help-inline">
              <summary>Help</summary>
              <p>
                Set <code>MINDTRACE_MODEL_DIRS</code> and{" "}
                <code>MINDTRACE_LLAMA_SERVER_BINARY</code> in your local{" "}
                <code>.env</code>. Start the worker with{" "}
                <code>uv run mindtrace worker start</code>. Services must stay
                on localhost.
              </p>
              <a href="/api/v1/docs" target="_blank" rel="noreferrer">
                API reference
              </a>
            </details>
          </div>
        )}
      </main>
    </>
  );
}
