import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { post, request } from "../api";
import type { Dataset, DatasetDetail, Model, Specification } from "../types";
import { Empty, ErrorNotice, human, Loading, SearchField } from "./ui";
function storedFolder(): string | null {
  try {
    return localStorage.getItem("mindtrace-model-folder");
  } catch {
    return null;
  }
}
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
  const [path, setPath] = useState<string | null>(storedFolder);
  const [detail, setDetail] = useState<Model | null>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const roots = useQuery({
    queryKey: ["model-directories"],
    queryFn: ({ signal }) =>
      request<{ directories: string[] }>("/models/directories", { signal }),
  });
  const folder = path ?? roots.data?.directories[0] ?? "";
  const scan = useMutation({
    mutationFn: (directory: string) =>
      post("/models/discover", { directories: [directory] }),
    onSuccess: async (_result, directory) => {
      try {
        localStorage.setItem("mindtrace-model-folder", directory);
      } catch {
        /* The input still works when browser storage is unavailable. */
      }
      await client.invalidateQueries({ queryKey: ["models"] });
    },
  });
  const check = useMutation({
    mutationFn: (id: string) =>
      post<{ runtime_version: string | null }>(
        `/models/${encodeURIComponent(id)}/validate`,
      ),
  });
  useEffect(() => {
    if (detail && !dialog.current?.open) dialog.current?.showModal();
    if (!detail && dialog.current?.open) dialog.current.close();
  }, [detail]);
  return (
    <>
      <div className="model-folder">
        <label>
          Model folder
          <input
            aria-label="Model folder"
            placeholder="/home/you/models"
            value={folder}
            disabled={scan.isPending}
            onChange={(e) => setPath(e.target.value)}
          />
        </label>
        <button
          type="button"
          className="button secondary small"
          disabled={!folder.trim() || scan.isPending || check.isPending}
          onClick={() => scan.mutate(folder.trim())}
        >
          {scan.isPending ? "Scanning…" : "Scan folder"}
        </button>
      </div>
      <div className="list-toolbar">
        {models.length > 4 ? (
          <SearchField
            value={search}
            onChange={setSearch}
            placeholder="Search"
            label="Search models"
          />
        ) : (
          <span className="muted">{models.length} models</span>
        )}
        <small>{draft.model_ids.length} selected</small>
      </div>
      <ErrorNotice error={error || roots.error || scan.error || check.error} />
      {scan.isSuccess && <small role="status">Scan complete.</small>}
      {check.isSuccess && (
        <p role="status" className="inline-success">
          Model verified. Runtime:{" "}
          {check.data.runtime_version || "unknown version"}. This does not
          confirm GPU use.
        </p>
      )}
      {loading ? (
        <Loading />
      ) : !error && !models.length ? (
        <Empty title="No models found">
          Enter your model folder and scan it.
        </Empty>
      ) : (
        <div className="model-options compact-models">
          {models
            .filter((m) =>
              m.filename.toLowerCase().includes(search.toLowerCase()),
            )
            .map((m) => (
              <div
                className={`model-row ${draft.model_ids.includes(m.id) ? "selected" : ""}`}
                key={m.id}
              >
                <label title={m.filename}>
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
                  <strong>{m.filename}</strong>
                  <small>
                    {m.quantization || "Unknown"} ·{" "}
                    {(m.file_size / 1024 ** 3).toFixed(1)} GB
                  </small>
                </label>
                <button
                  type="button"
                  className="model-detail-button"
                  aria-label={`Details for ${m.filename}`}
                  onClick={() => {
                    check.reset();
                    setDetail(m);
                  }}
                >
                  Details
                </button>
              </div>
            ))}
        </div>
      )}
      <dialog
        ref={dialog}
        className="model-dialog"
        onClose={() => setDetail(null)}
        onCancel={() => setDetail(null)}
        onClick={(e) => {
          if (e.target === e.currentTarget) dialog.current?.close();
        }}
      >
        {detail && (
          <>
            <div className="dialog-heading">
              <h2>Model details</h2>
              <button
                type="button"
                className="button secondary small"
                onClick={() => dialog.current?.close()}
              >
                Close
              </button>
            </div>
            <h3>{detail.filename}</h3>
            <dl className="model-detail-list">
              {[
                ["Architecture", detail.architecture || "Unknown"],
                ["Quantization", detail.quantization || "Unknown"],
                [
                  "File size",
                  `${(detail.file_size / 1024 ** 3).toFixed(2)} GB`,
                ],
                [
                  "Context length",
                  detail.context_length?.toLocaleString() || "Unknown",
                ],
                ["Compatibility", detail.compatibility],
                ["Model ID", detail.id],
                ["Fingerprint", detail.fingerprint],
              ].map(([label, value]) => (
                <div key={label}>
                  <dt>{label}</dt>
                  <dd>{value}</dd>
                </div>
              ))}
            </dl>
            <ErrorNotice error={check.error} />
            {check.isSuccess && (
              <p role="status" className="inline-success">
                Identity verified. Runtime:{" "}
                {check.data.runtime_version || "unknown version"}.
              </p>
            )}
            <button
              type="button"
              className="button secondary small"
              disabled={check.isPending || scan.isPending}
              onClick={() => check.mutate(detail.id)}
            >
              {check.isPending ? "Checking…" : "Check model"}
            </button>
          </>
        )}
      </dialog>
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
              <div
                className={`question-option ${draft.case_ids.includes(c.case_id) ? "selected" : ""}`}
                key={c.case_id}
              >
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
                  <summary>Details</summary>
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
