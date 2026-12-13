import type { ReactNode } from "react";
import {
  AlertCircle,
  ArrowRight,
  LoaderCircle,
  Search,
  Inbox,
} from "lucide-react";
import { ApiError } from "../api";
export const human = (s: string) =>
  s.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());
export const pct = (n: number | null | undefined) =>
  n == null ? "Not available" : `${(n * 100).toFixed(1)}%`;
export const date = (s: string | null) =>
  s
    ? new Date(s).toLocaleString(undefined, {
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      })
    : "Not started";
export const terminal = (s: string) =>
  ["completed", "completed_with_errors", "cancelled", "failed"].includes(s);
export function Status({ state }: { state: string }) {
  return (
    <span className={`status status-${state}`}>
      <span aria-hidden="true" />
      {human(state)}
    </span>
  );
}
export function SectionHeading({
  number,
  title,
  children,
  action,
}: {
  number: string;
  title: string;
  children: ReactNode;
  action?: ReactNode;
}) {
  return (
    <div className="section-heading">
      <div className="section-title">
        <span className="step-number">{number}</span>
        <div>
          <h2>{title}</h2>
          <p>{children}</p>
        </div>
      </div>
      {action}
    </div>
  );
}
export function ErrorNotice({
  error,
  retry,
}: {
  error: unknown;
  retry?: () => void;
}) {
  if (!error) return null;
  return (
    <div role="alert" className="notice error">
      <AlertCircle size={19} />
      <div>
        <strong>
          {error instanceof Error ? error.message : "Something went wrong."}
        </strong>
        {error instanceof ApiError && error.requestId && (
          <small>Request reference: {error.requestId}</small>
        )}
        {error instanceof ApiError && error.details != null && (
          <details>
            <summary>Request details</summary>
            <pre>{JSON.stringify(error.details, null, 2)}</pre>
          </details>
        )}
        {retry && (
          <button type="button" className="text-button" onClick={retry}>
            Try again <ArrowRight size={14} />
          </button>
        )}
      </div>
    </div>
  );
}
export function Loading({ label = "Loading…" }: { label?: string }) {
  return (
    <div className="loading" role="status">
      <LoaderCircle className="spin" size={20} />
      {label}
    </div>
  );
}
export function Empty({
  title,
  children,
  action,
}: {
  title: string;
  children: ReactNode;
  action?: ReactNode;
}) {
  return (
    <div className="empty">
      <span className="empty-icon">
        <Inbox size={23} />
      </span>
      <h3>{title}</h3>
      <p>{children}</p>
      {action}
    </div>
  );
}
export function SearchField({
  value,
  onChange,
  placeholder = "Search",
  label = "Search",
}: {
  value: string;
  onChange: (v: string) => void;
  placeholder?: string;
  label?: string;
}) {
  return (
    <label className="search">
      <Search size={17} />
      <input
        aria-label={label}
        type="search"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
      />
    </label>
  );
}
export function Pager({
  offset,
  total,
  size,
  onChange,
}: {
  offset: number;
  total: number;
  size: number;
  onChange: (offset: number) => void;
}) {
  if (!total) return null;
  return (
    <div className="pager">
      <small>
        {offset + 1}–{Math.min(offset + size, total)} of {total}
      </small>
      <div>
        <button
          type="button"
          className="button subtle small"
          disabled={offset === 0}
          onClick={() => onChange(Math.max(0, offset - size))}
        >
          Previous
        </button>
        <button
          type="button"
          className="button subtle small"
          disabled={offset + size >= total}
          onClick={() => onChange(offset + size)}
        >
          Next
        </button>
      </div>
    </div>
  );
}
