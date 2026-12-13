import type { DatasetDetail, Page } from "./types";
export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public requestId?: string,
    public details?: unknown,
  ) {
    super(message);
    this.name = "ApiError";
  }
}
export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api/v1${path}`, {
      ...init,
      headers: {
        ...(init?.body ? { "Content-Type": "application/json" } : {}),
        ...init?.headers,
      },
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError")
      throw error;
    throw new ApiError(
      "Cannot reach MindTrace. Check that the API is running, then try again.",
      0,
    );
  }
  if (!response.ok) {
    const data = await response.json().catch(() => null);
    throw new ApiError(
      data?.error?.message ||
        `The request failed (${response.status}). Please try again.`,
      response.status,
      data?.error?.request_id,
      data?.error?.details,
    );
  }
  return response.json() as Promise<T>;
}
export const post = <T>(path: string, body?: unknown, key?: string) =>
  request<T>(path, {
    method: "POST",
    body: body === undefined ? undefined : JSON.stringify(body),
    headers: key ? { "Idempotency-Key": key } : undefined,
  });
export async function allItems<T>(
  path: string,
  signal?: AbortSignal,
): Promise<T[]> {
  const items: T[] = [];
  let offset = 0;
  for (;;) {
    const page = await request<Page<T>>(
      `${path}${path.includes("?") ? "&" : "?"}offset=${offset}&limit=100`,
      { signal },
    );
    items.push(...page.items);
    offset += page.items.length;
    if (offset >= page.total || page.items.length === 0) return items;
  }
}
export async function datasetCases(
  id: string,
  version: string,
  signal?: AbortSignal,
): Promise<DatasetDetail> {
  const base = `/datasets/${encodeURIComponent(id)}/${encodeURIComponent(version)}`;
  const first = await request<DatasetDetail>(`${base}?offset=0&limit=100`, {
    signal,
  });
  const cases = [...first.cases];
  while (cases.length < first.case_count) {
    const page = await request<DatasetDetail>(
      `${base}?offset=${cases.length}&limit=100`,
      { signal },
    );
    if (!page.cases.length)
      throw new Error(
        "Some questions could not be loaded. Try refreshing the dataset.",
      );
    cases.push(...page.cases);
  }
  return { ...first, cases };
}
export async function download(path: string, filename: string): Promise<void> {
  const response = await fetch(`/api/v1${path}`);
  if (!response.ok) {
    const data = await response.json().catch(() => null);
    throw new ApiError(
      data?.error?.message || "The download could not be prepared.",
      response.status,
      data?.error?.request_id,
    );
  }
  const url = URL.createObjectURL(await response.blob());
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
