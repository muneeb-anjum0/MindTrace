import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { allItems, post, request } from "../api";
import type { Experiment } from "../types";
import {
  date,
  Empty,
  ErrorNotice,
  Loading,
  Pager,
  Status,
  terminal,
} from "./ui";
export function RunHistory({
  runs,
  selected,
  chooseRun,
  deleted,
  trash,
  setTrash,
}: {
  runs: Experiment[];
  selected: string;
  chooseRun: (id: string) => void;
  deleted: (id: string) => void;
  trash: boolean;
  setTrash: (value: boolean) => void;
}) {
  const client = useQueryClient();
  const [confirm, setConfirm] = useState<Experiment | null>(null);
  const [offset, setOffset] = useState(0);
  const trashed = useQuery({
    queryKey: ["experiments", "trash"],
    queryFn: ({ signal }) =>
      allItems<Experiment>("/experiments?deleted=true", signal),
    enabled: trash,
  });
  const refresh = async () => {
    await client.invalidateQueries({ queryKey: ["experiments"] });
  };
  const remove = useMutation({
    mutationFn: (id: string) =>
      request<Experiment>(`/experiments/${encodeURIComponent(id)}`, {
        method: "DELETE",
      }),
    onSuccess: async (run) => {
      setConfirm(null);
      await refresh();
      deleted(run.experiment_id);
      setOffset(0);
    },
  });
  const restore = useMutation({
    mutationFn: (id: string) =>
      post(`/experiments/${encodeURIComponent(id)}/restore`),
    onSuccess: async () => {
      await refresh();
      setOffset(0);
    },
  });
  const items = trash ? trashed.data || [] : runs;
  return (
    <div className="run-history">
      <div className="history-toolbar">
        <div className="history-toggle">
          <button
            aria-pressed={!trash}
            className={!trash ? "active" : ""}
            onClick={() => {
              setTrash(false);
              setOffset(0);
            }}
          >
            Past runs <span>{runs.length}</span>
          </button>
          <button
            aria-pressed={trash}
            className={trash ? "active" : ""}
            onClick={() => {
              setTrash(true);
              setOffset(0);
            }}
          >
            Trash
          </button>
        </div>
      </div>
      <ErrorNotice error={remove.error || restore.error || trashed.error} />
      {trash && trashed.isPending ? (
        <Loading />
      ) : trash && trashed.isError ? null : !items.length ? (
        <Empty title={trash ? "Trash is empty" : "No runs yet"}>
          {trash
            ? "Deleted runs can be restored here."
            : "Start an experiment to see it here."}
        </Empty>
      ) : (
        <>
          <div className="run-cards">
            {items.slice(offset, offset + 6).map((run) => (
              <article
                className={`run-card ${!trash && selected === run.experiment_id ? "selected" : ""}`}
                key={run.experiment_id}
              >
                <button
                  className="run-card-open"
                  disabled={trash}
                  aria-pressed={!trash && selected === run.experiment_id}
                  aria-label={`Open ${run.name} from ${date(run.created_at)}`}
                  onClick={() => chooseRun(run.experiment_id)}
                >
                  <span className="run-card-title">
                    <strong title={run.name}>{run.name}</strong>
                    <small>
                      {date(run.created_at)} ·{" "}
                      {Math.round(run.progress * run.planned_tasks)}/
                      {run.planned_tasks} tasks
                    </small>
                  </span>
                  <Status state={run.state} />
                  {!trash && (
                    <span className="run-card-view">
                      {selected === run.experiment_id ? "Selected" : "Open"}
                    </span>
                  )}
                </button>
                <div className="run-card-actions">
                  {trash ? (
                    <button
                      className="text-button"
                      disabled={restore.isPending}
                      onClick={() => restore.mutate(run.experiment_id)}
                    >
                      Restore
                    </button>
                  ) : (
                    <button
                      className="text-button delete-run"
                      aria-label={`Delete ${run.name}`}
                      disabled={!terminal(run.state) || remove.isPending}
                      title={
                        terminal(run.state)
                          ? "Move to Trash"
                          : "Cancel the run and wait for it to finish first"
                      }
                      onClick={() => {
                        remove.reset();
                        setConfirm(run);
                      }}
                    >
                      Delete
                    </button>
                  )}
                </div>
              </article>
            ))}
          </div>
          <Pager
            offset={offset}
            total={items.length}
            size={6}
            onChange={setOffset}
          />
        </>
      )}
      {confirm && (
        <div className="delete-confirm notice warning" role="alert">
          <div>
            <strong>Delete “{confirm.name}”?</strong>
            <p>You can restore it from Trash.</p>
            <div className="actions">
              <button
                className="button danger-button small"
                disabled={remove.isPending}
                onClick={() => remove.mutate(confirm.experiment_id)}
              >
                {remove.isPending ? "Deleting…" : "Delete run"}
              </button>
              <button
                className="button secondary small"
                disabled={remove.isPending}
                onClick={() => setConfirm(null)}
              >
                Keep run
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
