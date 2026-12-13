import { afterEach, describe, expect, it, vi } from "vitest";
import { allItems, ApiError, datasetCases, post, request } from "./api";
import { pct } from "./components/ui";
afterEach(() => vi.unstubAllGlobals());
describe("API client", () => {
  it("preserves the submission key and backend error details on retry", async () => {
    const fetcher = vi.fn(
      async (_url: RequestInfo | URL, _init?: RequestInit) =>
        new Response(
          JSON.stringify({
            error: {
              message: "Inputs changed",
              request_id: "reference-1",
              details: { reason: "fingerprint" },
            },
          }),
          { status: 409 },
        ),
    );
    vi.stubGlobal("fetch", fetcher);
    for (let n = 0; n < 2; n++)
      await expect(
        post("/experiments", { specification: {} }, "same-key"),
      ).rejects.toMatchObject({
        message: "Inputs changed",
        status: 409,
        requestId: "reference-1",
        details: { reason: "fingerprint" },
      });
    expect(
      new Headers(fetcher.mock.calls[0][1]?.headers).get("Idempotency-Key"),
    ).toBe("same-key");
    expect(
      new Headers(fetcher.mock.calls[1][1]?.headers).get("Idempotency-Key"),
    ).toBe("same-key");
  });
  it("loads registry pages past the API page limit", async () => {
    const fetcher = vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [{ id: "a" }], total: 2 })),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ items: [{ id: "b" }], total: 2 })),
      );
    vi.stubGlobal("fetch", fetcher);
    expect(await allItems("/models")).toEqual([{ id: "a" }, { id: "b" }]);
    expect(fetcher.mock.calls[1][0]).toContain("offset=1");
  });
  it("fails instead of silently planning from an incomplete question list", async () => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValueOnce(
          new Response(
            JSON.stringify({ cases: [{ case_id: "one" }], case_count: 2 }),
          ),
        )
        .mockResolvedValueOnce(
          new Response(JSON.stringify({ cases: [], case_count: 2 })),
        ),
    );
    await expect(datasetCases("set", "1")).rejects.toThrow(
      "Some questions could not be loaded",
    );
  });
  it("explains connection failures and keeps unknown accuracy distinct from zero", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("network")));
    await expect(request("/models")).rejects.toBeInstanceOf(ApiError);
    expect(pct(null)).toBe("Not available");
    expect(pct(0)).toBe("0.0%");
  });
});
