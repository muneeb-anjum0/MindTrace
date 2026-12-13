import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { post } from "../api";
import type { Dataset, DatasetDetail, Model, Specification } from "../types";
import { Empty, ErrorNotice, human, Loading, SearchField } from "./ui";
export function ModelStep({
  models,
  loading,
  error,
  draft,
  change,
}: {
  models: Model[];
  loading: boolean;
  error: unknown;
  draft: Specification;
  change: (d: Specification) => void;
}) {
  const client = useQueryClient();
  const [search, setSearch] = useState("");
  const scan = useMutation({
    mutationFn: () => post("/models/discover"),
    onSuccess: () => client.invalidateQueries({ queryKey: ["models"] }),
  });
  const check = useMutation({
    mutationFn: (id: string) =>
      post<{ runtime_version: string | null }>(
        `/models/${encodeURIComponent(id)}/validate`,
      ),
  });
  return (
    <>
      <div className="list-toolbar">
        {models.length > 4 ? (
          <SearchField
            value={search}
            onChange={setSearch}
            placeholder="Search"
            label="Search models"
          />
        ) : (
          <span className="muted">{draft.model_ids.length} selected</span>
        )}
        <button
          type="button"
          className="button secondary small"
          disabled={scan.isPending || check.isPending}
          onClick={() => scan.mutate()}
        >
          {scan.isPending ? "Scanning…" : "Scan for models"}
        </button>
      </div>
      <ErrorNotice error={error || scan.error || check.error} />
      {scan.isSuccess && (
        <small role="status">{models.length} models found.</small>
      )}
      {check.isSuccess && (
        <p role="status" className="inline-success">
          Model verified. Runtime:{" "}
          {check.data.runtime_version || "unknown version"}. GPU use is not
          confirmed by this check.
        </p>
      )}
      {loading ? (
        <Loading />
      ) : !error && !models.length ? (
        <Empty title="No models found">
          Set your GGUF folder in <code>MINDTRACE_MODEL_DIRS</code>, then scan.
        </Empty>
      ) : (
        <div className="model-options">
          {models
            .filter((m) =>
              m.filename.toLowerCase().includes(search.toLowerCase()),
            )
            .map((m) => (
              <div
                className={`model-option ${draft.model_ids.includes(m.id) ? "selected" : ""}`}
                key={m.id}
              >
                <label>
                  <input
                    type="checkbox"
                    checked={draft.model_ids.includes(m.id)}
                    disabled={
                      !draft.model_ids.includes(m.id) &&
                      draft.model_ids.length >= 16
                    }
                    onChange={() =>
                      change({
                        ...draft,
                        model_ids: draft.model_ids.includes(m.id)
                          ? draft.model_ids.filter((id) => id !== m.id)
                          : [...draft.model_ids, m.id],
                      })
                    }
                  />
                  <span>
                    <strong>{m.filename}</strong>
                    <small>
                      {m.quantization || "Unknown quantization"} ·{" "}
                      {(m.file_size / 1024 ** 3).toFixed(2)} GB
                    </small>
                  </span>
                </label>
                <details>
                  <summary>Details</summary>
                  <div className="model-details">
                    <p>
                      {m.architecture || "Unknown architecture"} · Context:{" "}
                      {m.context_length?.toLocaleString() || "unknown"}
                    </p>
                    <small>ID: {m.id}</small>
                    <small>Fingerprint: {m.fingerprint}</small>
                    <p>Compatibility record: {m.compatibility}</p>
                    <button
                      type="button"
                      className="button secondary small"
                      disabled={check.isPending || scan.isPending}
                      onClick={() => check.mutate(m.id)}
                    >
                      {check.isPending && check.variables === m.id
                        ? "Checking…"
                        : "Check model"}
                    </button>
                  </div>
                </details>
              </div>
            ))}
        </div>
      )}
    </>
  );
}
export function QuestionStep({
  datasets,
  dataset,
  questions,
  loading,
  error,
  draft,
  change,
}: {
  datasets: Dataset[];
  dataset?: Dataset;
  questions?: DatasetDetail;
  loading: boolean;
  error: unknown;
  draft: Specification;
  change: (d: Specification) => void;
}) {
  const [search, setSearch] = useState("");
  const visible = (questions?.cases || []).filter((c) =>
    `${c.prompt} ${c.case_id} ${c.category}`
      .toLowerCase()
      .includes(search.toLowerCase()),
  );
  return (
    <>
      <label className="field">
        Dataset
        <select
          value={
            dataset ? JSON.stringify([dataset.dataset_id, dataset.version]) : ""
          }
          onChange={(e) => {
            const [id, version] = JSON.parse(e.target.value) as string[];
            setSearch("");
            change({
              ...draft,
              dataset_id: id,
              dataset_version: version,
              case_ids: [],
            });
          }}
        >
          {!datasets.length && <option value="">No datasets</option>}
          {datasets.map((d) => (
            <option
              key={`${d.dataset_id}/${d.version}`}
              value={JSON.stringify([d.dataset_id, d.version])}
            >
              {d.dataset_id} · v{d.version} · {d.case_count} questions
            </option>
          ))}
        </select>
      </label>
      <div className="question-tools">
        <SearchField
          value={search}
          onChange={setSearch}
          placeholder="Search questions"
          label="Search questions"
        />
        <button
          type="button"
          className="text-button"
          disabled={!questions || !!error}
          onClick={() =>
            change({
              ...draft,
              case_ids:
                draft.case_ids.length === questions?.cases.length
                  ? []
                  : questions?.cases.map((c) => c.case_id) || [],
            })
          }
        >
          {draft.case_ids.length === questions?.cases.length
            ? "Clear"
            : "Select all"}
        </button>
        <small>{draft.case_ids.length} selected</small>
      </div>
      <ErrorNotice error={error} />
      {loading ? (
        <Loading />
      ) : (
        questions && (
          <div className="question-options">
            {visible.map((c) => (
              <div className="question-option" key={c.case_id}>
                <label>
                  <input
                    type="checkbox"
                    checked={draft.case_ids.includes(c.case_id)}
                    onChange={() =>
                      change({
                        ...draft,
                        case_ids: draft.case_ids.includes(c.case_id)
                          ? draft.case_ids.filter((id) => id !== c.case_id)
                          : [...draft.case_ids, c.case_id],
                      })
                    }
                  />
                  <span>
                    <strong>{c.prompt}</strong>
                  </span>
                </label>
                <details>
                  <summary>Answer details</summary>
                  <p>
                    {c.expected_answer ??
                      (c.accepted_answers.length
                        ? c.accepted_answers.join(", ")
                        : "See evaluator criteria")}
                  </p>
                  <small>
                    {human(c.evaluator)} · {c.provenance}
                  </small>
                  {c.evidence && <p>{c.evidence}</p>}
                </details>
              </div>
            ))}
            {!visible.length && (
              <p className="field-hint">No matching questions.</p>
            )}
          </div>
        )
      )}
      <DatasetImport />
    </>
  );
}
function DatasetImport() {
  const client = useQueryClient();
  const [payload, setPayload] = useState({
    dataset_id: "",
    version: "1.0.0",
    jsonl: "",
  });
  const [validated, setValidated] = useState("");
  const [fileError, setFileError] = useState("");
  const validation = useMutation({
    mutationFn: (data: typeof payload) =>
      post<Dataset>("/datasets/validate", data),
    onSuccess: (_result, data) => setValidated(JSON.stringify(data)),
  });
  const saving = useMutation({
    mutationFn: () => post<Dataset>("/datasets/import", payload),
    onSuccess: () => client.invalidateQueries({ queryKey: ["datasets"] }),
  });
  return (
    <details className="import-details">
      <summary>Import questions</summary>
      <form
        onChange={() => {
          setValidated("");
          validation.reset();
          saving.reset();
        }}
        onSubmit={(e) => {
          e.preventDefault();
          validation.mutate({ ...payload });
        }}
      >
        <p className="field-hint">
          Upload a JSONL dataset in MindTrace’s existing format. Use a new
          version when changing questions.
        </p>
        <div className="form-grid three">
          <label>
            Dataset name
            <input
              required
              maxLength={160}
              value={payload.dataset_id}
              onChange={(e) =>
                setPayload({ ...payload, dataset_id: e.target.value })
              }
              placeholder="my-questions"
            />
          </label>
          <label>
            Version
            <input
              required
              maxLength={80}
              value={payload.version}
              onChange={(e) =>
                setPayload({ ...payload, version: e.target.value })
              }
            />
          </label>
          <label>
            JSONL file
            <input
              type="file"
              accept=".jsonl,.json,text/plain,application/json"
              onChange={async (e) => {
                const file = e.target.files?.[0];
                setPayload((v) => ({ ...v, jsonl: "" }));
                setValidated("");
                if (!file) return;
                if (file.size > 5 * 1024 * 1024) {
                  setFileError("Choose a file smaller than 5 MiB.");
                  return;
                }
                setFileError("");
                try {
                  const jsonl = await file.text();
                  setPayload((v) => ({ ...v, jsonl }));
                } catch {
                  setFileError("The file could not be read. Choose it again.");
                }
              }}
            />
          </label>
        </div>
        <ErrorNotice
          error={
            fileError ? new Error(fileError) : validation.error || saving.error
          }
        />
        {validated === JSON.stringify(payload) && (
          <p role="status" className="inline-success">
            Valid dataset: {validation.data?.case_count} questions.
          </p>
        )}
        {saving.isSuccess && (
          <p role="status" className="inline-success">
            Imported. Select the dataset above.
          </p>
        )}
        <div className="actions">
          <button
            className="button secondary small"
            disabled={
              !payload.jsonl ||
              !payload.dataset_id.trim() ||
              !payload.version.trim() ||
              !!fileError ||
              validation.isPending ||
              saving.isPending
            }
          >
            {validation.isPending ? "Checking…" : "Check file"}
          </button>
          <button
            className="button primary small"
            type="button"
            disabled={
              validated !== JSON.stringify(payload) ||
              saving.isPending ||
              saving.isSuccess
            }
            onClick={() => saving.mutate()}
          >
            {saving.isPending ? "Importing…" : "Import questions"}
          </button>
        </div>
      </form>
    </details>
  );
}
