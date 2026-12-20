import type { Specification } from "../types";
export const variationChoices = [
  ["paraphrasing", "Rephrase"],
  ["formatting_changes", "Reformat"],
  ["distractor_context", "Add distraction"],
  ["leading_questions", "Suggest an answer"],
  ["false_premises", "False premise"],
  ["conflicting_evidence", "Conflicting evidence"],
  ["instruction_ordering", "Reorder instructions"],
  ["authority_framing", "Mention authority"],
];
export function ExperimentForm({
  draft,
  change,
  approve,
  setApprove,
  review,
  pending,
  ready,
}: {
  draft: Specification;
  change: (d: Specification) => void;
  approve: boolean;
  setApprove: (v: boolean) => void;
  review: () => void;
  pending: boolean;
  ready: boolean;
}) {
  const gen = draft.generation_configs[0];
  const update = (key: string, value: number) =>
    change({ ...draft, generation_configs: [{ ...gen, [key]: value }] });
  return (
    <form
      onInvalid={(e) => {
        const d = (e.target as HTMLElement).closest("details");
        if (d) d.open = true;
      }}
      onSubmit={(e) => {
        e.preventDefault();
        review();
      }}
    >
      <fieldset disabled={pending}>
        <details className="options">
          <summary>Run settings</summary>
          <label className="field">
            Experiment name
            <input
              required
              maxLength={160}
              placeholder="My experiment"
              value={draft.name}
              onChange={(e) => change({ ...draft, name: e.target.value })}
            />
          </label>
          <div className="form-grid">
            <label>
              Repetitions
              <input
                type="number"
                required
                min={1}
                max={100}
                value={draft.repetitions}
                onChange={(e) =>
                  change({ ...draft, repetitions: Number(e.target.value) })
                }
              />
            </label>
            <label>
              Answer length (tokens)
              <input
                type="number"
                required
                min={1}
                max={8192}
                value={gen.max_tokens}
                onChange={(e) => update("max_tokens", Number(e.target.value))}
              />
            </label>
          </div>
          <p className="field-hint">
            The token limit includes reasoning. Thinking models may need
            1024–2048 tokens to reach a final answer; larger limits take longer.
          </p>
          <details className="advanced">
            <summary>
              Prompt variations{" "}
              <span>
                {draft.mutations.length
                  ? `${draft.mutations.length} selected`
                  : "Optional"}
              </span>
            </summary>
            <div className="variation-grid">
              {variationChoices.map(([id, label]) => (
                <label
                  className={`variation ${draft.mutations.some((m) => m.strategy === id) ? "selected" : ""}`}
                  key={id}
                >
                  <input
                    type="checkbox"
                    checked={draft.mutations.some((m) => m.strategy === id)}
                    onChange={() =>
                      change({
                        ...draft,
                        mutations: draft.mutations.some(
                          (m) => m.strategy === id,
                        )
                          ? draft.mutations.filter((m) => m.strategy !== id)
                          : [
                              ...draft.mutations,
                              { strategy: id, parameters: {} },
                            ],
                      })
                    }
                  />
                  {label}
                </label>
              ))}
            </div>
          </details>
          <details className="advanced">
            <summary>Advanced settings</summary>
            <div className="form-grid advanced-grid">
              {(
                [
                  ["seed", "Seed", 0, Number.MAX_SAFE_INTEGER, 1],
                  ["context_size", "Context size", 128, 1048576, 1],
                  ["max_inference_count", "Task budget", 1, 1000000, 1],
                ] as const
              ).map(([key, label, min, max, step]) => (
                <label key={key}>
                  {label}
                  <input
                    type="number"
                    required
                    min={min}
                    max={max}
                    step={step}
                    value={draft[key]}
                    onChange={(e) =>
                      change({ ...draft, [key]: Number(e.target.value) })
                    }
                  />
                </label>
              ))}
              <label>
                Temperature
                <input
                  type="number"
                  required
                  min={0}
                  max={2}
                  step={0.1}
                  value={gen.temperature}
                  onChange={(e) =>
                    update("temperature", Number(e.target.value))
                  }
                />
              </label>
              <label>
                Top-p
                <input
                  type="number"
                  required
                  min={0.01}
                  max={1}
                  step={0.01}
                  value={gen.top_p}
                  onChange={(e) => update("top_p", Number(e.target.value))}
                />
              </label>
            </div>
            <label className="check-label">
              <input
                type="checkbox"
                checked={approve}
                onChange={(e) => setApprove(e.target.checked)}
              />
              Allow tasks above this budget
            </label>
          </details>
        </details>
        <div className="step-actions">
          <span>
            {draft.model_ids.length} models · {draft.case_ids.length} questions
          </span>{" "}
          <button
            className="button primary"
            disabled={!ready || !draft.name.trim()}
          >
            {pending ? "Preparing…" : "Review test"}
          </button>
        </div>
      </fieldset>
    </form>
  );
}
