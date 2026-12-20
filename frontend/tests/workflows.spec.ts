import { test, expect, type Page } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";
const model = {
  id: "model-1",
  filename: "Local test fixture.gguf",
  architecture: "test",
  quantization: "Q4",
  file_size: 1000000000,
  context_length: 2048,
  compatibility: "test fixture",
  fingerprint: "test-fingerprint",
  chat_template_available: false,
};
const dataset = {
  dataset_id: "questions",
  version: "1.0.0",
  case_count: 1,
  categories: ["arithmetic"],
  source: "test fixture",
  fingerprint: "test-dataset",
};
const question = {
  case_id: "arithmetic-1",
  category: "arithmetic",
  prompt: "What is 18 minus 9?",
  expected_answer: "9",
  accepted_answers: [],
  evaluator: "numeric_correctness",
  provenance: "UI test fixture",
  supported_mutations: ["formatting_changes"],
  evidence: null,
};
const run = {
  experiment_id: "run-1",
  name: "UI test fixture",
  state: "completed",
  planned_tasks: 1,
  task_states: { succeeded: 1 },
  progress: 1,
  created_at: "2026-12-13T08:00:00Z",
  started_at: "2026-12-13T08:00:00Z",
  completed_at: "2026-12-13T08:01:00Z",
};
const analysis = {
  confidence_level: 0.95,
  independent_unit: "case",
  interval_method: "percentile",
  groups: {
    "model-1/arithmetic/baseline": {
      planned: 1,
      evaluated: 1,
      completed: 0,
      correct: 0,
      incorrect: 0,
      ambiguous: 1,
      unparseable: 0,
      unsupported: 0,
      errors: 0,
      accuracy: null,
      coverage: 1,
      accuracy_ci_lower: null,
      accuracy_ci_upper: null,
      meaning_preserving: true,
    },
  },
  model_comparisons: [],
  paired_comparisons: [],
};
async function setup(
  page: Page,
  options: {
    emptyModels?: boolean;
    failedModels?: boolean;
    state?: string;
  } = {},
) {
  await page.route("**/api/v1/**", async (route) => {
    const url = new URL(route.request().url());
    const path = url.pathname;
    let payload: unknown = {};
    if (path.endsWith("/system"))
      payload = {
        version: "0.1.0",
        database: "available",
        runtime_available: false,
        runtime_version: null,
        worker_active: false,
        cpu: null,
        gpu: null,
        gpu_memory: null,
      };
    else if (path.endsWith("/models/directories"))
      payload = { directories: ["/home/test/models"] };
    else if (path.endsWith("/models/discover"))
      payload = { items: [model], total: 1 };
    else if (path.endsWith("/models")) {
      if (options.failedModels)
        return route.fulfill({
          status: 503,
          json: {
            error: {
              message: "Model registry unavailable",
              request_id: "reference-test",
            },
          },
        });
      payload = {
        items: options.emptyModels ? [] : [model],
        total: options.emptyModels ? 0 : 1,
      };
    } else if (path.endsWith("/datasets"))
      payload = { items: [dataset], total: 1 };
    else if (path.endsWith("/datasets/questions/1.0.0"))
      payload = { ...dataset, cases: [question] };
    else if (path.endsWith("/experiments"))
      payload = {
        items: [{ ...run, state: options.state || run.state }],
        total: 1,
      };
    else if (path.endsWith("/run-1"))
      payload = { ...run, state: options.state || run.state };
    else if (path.endsWith("/statistics")) payload = analysis;
    else if (path.endsWith("/results"))
      payload = {
        items: [
          {
            ...question,
            task_id: "task-1",
            ordinal: 0,
            model_id: "model-1",
            strategy: "baseline",
            repetition: 0,
            seed: 42,
            state: "succeeded",
            outcome: "ambiguous",
            original_prompt: question.prompt,
            executed_prompt: question.prompt,
            response: "18 - 9 = 9",
            extracted_answer: null,
            evidence: [],
            details: { reason: "multiple numeric values" },
            error_message: null,
            duration_seconds: 1,
          },
        ],
        total: 1,
      };
    else if (path.endsWith("/events"))
      payload = {
        items: [
          { event_type: "task.claimed", occurred_at: "2026-12-20T10:00:00Z" },
          { event_type: "task.succeeded", occurred_at: "2026-12-20T10:01:00Z" },
        ],
        total: 2,
      };
    else if (path.endsWith("/manifest"))
      payload = { note: "UI test fixture manifest" };
    else
      return route.fulfill({
        status: 404,
        json: { error: { message: "Unexpected test request" } },
      });
    await route.fulfill({ json: payload });
  });
}
async function pickModel(page: Page) {
  await page.getByRole("checkbox", { name: /Local test fixture/ }).check();
}
async function pickQuestions(page: Page) {
  await page.getByRole("checkbox", { name: /What is 18 minus 9/ }).check();
}
async function openResults(page: Page) {
  await page
    .getByRole("navigation", { name: "Experiment steps" })
    .getByRole("button", { name: "Results", exact: true })
    .click();
}
test("setup gates review and preserves both selections", async ({ page }) => {
  await setup(page);
  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "Choose a model", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Review test", exact: true }),
  ).toBeDisabled();
  await expect(page.locator(".top-dock svg")).toHaveCount(0);
  await expect(page.locator("aside")).toHaveCount(0);
  await expect(page.getByLabel("Experiment name")).toBeHidden();
  await pickModel(page);
  await expect(
    page.getByRole("heading", { name: "Choose questions", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Review test", exact: true }),
  ).toBeDisabled();
  await pickQuestions(page);
  await expect(page.getByRole("button", { name: "Review test" })).toBeEnabled();
  await expect(
    page.getByRole("checkbox", { name: /Local test fixture/ }),
  ).toBeChecked();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
});
test("backend errors stay distinct from an empty model library", async ({
  page,
}) => {
  await setup(page, { failedModels: true });
  await page.goto("/");
  await expect(page.getByRole("alert")).toContainText(
    "Model registry unavailable",
  );
  await expect(
    page.getByRole("heading", { name: "No models found" }),
  ).toHaveCount(0);
});
test("an empty model list blocks Next", async ({ page }) => {
  await setup(page, { emptyModels: true });
  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "No models found" }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Review test", exact: true }),
  ).toBeDisabled();
});
test("Run submits the reviewed snapshot and preserves its key through failure and Back", async ({
  page,
}) => {
  await setup(page);
  let planned: unknown;
  const submissions: { key: string | undefined; body: unknown }[] = [];
  await page.route("**/api/v1/experiments/plan", async (route) => {
    planned = route.request().postDataJSON();
    await route.fulfill({
      json: {
        planned_inference_count: 1,
        dataset_case_count: 1,
        estimated_runtime_seconds: null,
        over_budget: false,
        over_budget_approved: false,
        mutation_skips: [],
      },
    });
  });
  await page.route(/\/api\/v1\/experiments$/, async (route) => {
    if (route.request().method() === "GET") return route.fallback();
    submissions.push({
      key: route.request().headers()["idempotency-key"],
      body: route.request().postDataJSON(),
    });
    if (submissions.length === 1) return route.abort("failed");
    await route.fulfill({
      status: 201,
      json: { experiment_id: "run-1", state: "queued", created: true },
    });
  });
  await page.goto("/");
  await pickModel(page);
  await pickQuestions(page);
  await page.getByText("Run settings", { exact: true }).click();
  await page
    .getByLabel("Experiment name", { exact: true })
    .fill("My first test");
  await page.getByRole("button", { name: "Review test", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Run", exact: true }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Start run", exact: true }).click();
  await expect(page.getByRole("alert")).toContainText("Cannot reach MindTrace");
  await page.getByRole("button", { name: "Back", exact: true }).click();
  await page.getByRole("button", { name: "Review test", exact: true }).click();
  await page.getByRole("button", { name: "Start run", exact: true }).click();
  await expect(page).toHaveURL(/\?experiment=run-1$/);
  await expect(
    page.getByRole("heading", { name: "Results", exact: true }),
  ).toBeVisible();
  expect(submissions).toHaveLength(2);
  expect(submissions[0].key).toBeTruthy();
  expect(submissions[0].key).toBe(submissions[1].key);
  expect(submissions[0].body).toEqual(planned);
  expect(submissions[1].body).toEqual(planned);
});
test("results preserve ambiguity and unknown accuracy is not shown as zero", async ({
  page,
}) => {
  await setup(page);
  await page.goto("/");
  await openResults(page);
  await page.locator(".response>summary").click();
  await expect(page.getByText("18 - 9 = 9", { exact: true })).toBeVisible();
  await expect(page.locator(".response .status")).toHaveText("Ambiguous");
  await page
    .locator(".result-section>summary")
    .filter({ hasText: "Model scores" })
    .click();
  await expect(page.locator(".score strong")).toHaveText("No answers scored");
  await expect(page.locator(".score span")).toHaveText("1 unclear");
  await page.getByText("Score details").click();
  await expect(page.locator(".score")).toContainText("Not available");
  await expect(page.locator(".score")).toContainText("100.0%");
  await page.getByText("Run timeline").click();
  await expect(page.locator(".activity-list li span")).toHaveText([
    "Response saved",
    "Worker picked up a question",
  ]);
});
test("pause failures are visible and cancellation needs an explicit choice", async ({
  page,
}) => {
  await setup(page, { state: "running" });
  let cancelled = false;
  await page.route("**/run-1/pause", (route) =>
    route.fulfill({
      status: 409,
      json: { error: { message: "Run state changed. Refresh and try again." } },
    }),
  );
  await page.route("**/run-1/cancel", (route) => {
    cancelled = true;
    return route.fulfill({
      json: { state: "cancelling", note: "Cancellation requested." },
    });
  });
  await page.goto("/");
  await openResults(page);
  await page.getByRole("button", { name: "Pause run" }).click();
  await expect(page.getByRole("alert")).toContainText("Run state changed");
  await page.getByRole("button", { name: "Cancel run", exact: true }).click();
  expect(cancelled).toBe(false);
  await page.getByRole("button", { name: "Yes, cancel run" }).click();
  await expect.poll(() => cancelled).toBe(true);
});
test("results support keyed replay and JSON download", async ({ page }) => {
  await setup(page);
  let key: string | undefined;
  await page.route("**/run-1/replay", (route) => {
    key = route.request().headers()["idempotency-key"];
    return route.fulfill({ json: { experiment_id: "run-2", state: "queued" } });
  });
  await page.route("**/run-1/export?format=json", (route) =>
    route.fulfill({
      contentType: "application/json",
      body: '{"fixture":true}',
    }),
  );
  await page.goto("/");
  await openResults(page);
  await page
    .locator(".result-section>summary")
    .filter({ hasText: "Downloads & replay" })
    .click();
  const downloaded = page.waitForEvent("download");
  await page.getByRole("button", { name: "Download JSON" }).click();
  expect((await downloaded).suggestedFilename()).toBe("mindtrace-run-1.json");
  await page.getByRole("button", { name: "Replay experiment" }).click();
  await expect(
    page.getByRole("button", { name: "Show the new run" }),
  ).toBeVisible();
  expect(key).toBeTruthy();
});
test("changed dataset imports require validation again", async ({ page }) => {
  await setup(page);
  await page.route("**/datasets/validate", (route) =>
    route.fulfill({ json: dataset }),
  );
  await page.goto("/");
  await pickModel(page);
  await page.locator(".import-details>summary").click();
  await page.getByLabel("Dataset name", { exact: true }).fill("test-questions");
  await page.getByLabel("JSONL file").setInputFiles({
    name: "questions.jsonl",
    mimeType: "text/plain",
    buffer: Buffer.from("{}"),
  });
  await page.getByRole("button", { name: "Check file" }).click();
  await expect(
    page.getByRole("button", { name: "Import questions" }),
  ).toBeEnabled();
  await page.getByLabel("Version", { exact: true }).fill("2.0.0");
  await expect(
    page.getByRole("button", { name: "Import questions" }),
  ).toBeDisabled();
});
test("steps stay dark, respect reduced motion, pass AA checks and fit mobile", async ({
  page,
}) => {
  await setup(page);
  await page.emulateMedia({ colorScheme: "dark", reducedMotion: "reduce" });
  await page.goto("/");
  async function audit() {
    await expect(page.locator("h1")).toBeVisible();
    expect(
      await page
        .locator("body")
        .evaluate((el) => getComputedStyle(el).colorScheme),
    ).toBe("dark");
    expect(
      await page
        .locator("h1")
        .evaluate((el) => getComputedStyle(el.parentElement!).animationName),
    ).toBe("none");
    const report = await new AxeBuilder({ page })
      .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
      .analyze();
    expect(
      report.violations.map((v) => ({
        id: v.id,
        nodes: v.nodes.map((n) => n.failureSummary),
      })),
    ).toEqual([]);
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= window.innerWidth,
      ),
    ).toBe(true);
  }
  await audit();
  await pickModel(page);
  await audit();
  await pickQuestions(page);
  await audit();
  await openResults(page);
  await page.locator(".response>summary").click();
  await page
    .locator(".result-section>summary")
    .filter({ hasText: "Model scores" })
    .click();
  await expect(page.locator(".score")).toBeVisible();
  await audit();
});

test("navigation fits a narrow phone viewport", async ({ page }) => {
  await setup(page);
  await page.setViewportSize({ width: 320, height: 800 });
  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "Choose a model", exact: true }),
  ).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
});

test("model folder scanning and compact details", async ({ page }) => {
  await setup(page);
  await page.goto("/");
  await page.getByLabel("Model folder").fill("/home/test/another-folder");
  const scan = page.waitForRequest((request) =>
    request.url().endsWith("/models/discover"),
  );
  await page.getByRole("button", { name: "Scan folder" }).click();
  expect((await scan).postDataJSON()).toEqual({
    directories: ["/home/test/another-folder"],
  });
  await page
    .getByRole("button", { name: /Details for Local test fixture/ })
    .click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).not.toBeVisible();
});

test("run cards disable deletion for active runs", async ({ page }) => {
  await setup(page, { state: "running" });
  await page.goto("/");
  await page.getByRole("button", { name: "Results", exact: true }).click();
  await page.getByRole("button", { name: "View past runs" }).click();
  await expect(
    page.getByRole("button", { name: /Open UI test fixture/ }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Delete UI test fixture" }),
  ).toBeDisabled();
  await expect(page.getByLabel("Run", { exact: true })).toHaveCount(0);
});

test("deleted run cards can be restored from Trash", async ({ page }) => {
  await setup(page);
  let removed = false;
  await page.route("**/api/v1/experiments**", async (route) => {
    const url = new URL(route.request().url());
    if (
      url.pathname.endsWith("/run-1") &&
      route.request().method() === "DELETE"
    ) {
      removed = true;
      return route.fulfill({
        json: { ...run, deleted_at: "2026-12-13T10:00:00Z" },
      });
    }
    if (url.pathname.endsWith("/run-1/restore")) {
      removed = false;
      return route.fulfill({ json: { ...run, deleted_at: null } });
    }
    if (url.pathname.endsWith("/experiments")) {
      const visible =
        url.searchParams.get("deleted") === "true" ? removed : !removed;
      return route.fulfill({
        json: { items: visible ? [run] : [], total: visible ? 1 : 0 },
      });
    }
    return route.fallback();
  });
  await page.goto("/");
  await page.getByRole("button", { name: "Results", exact: true }).click();
  await page.getByRole("button", { name: "View past runs" }).click();
  await page.getByRole("button", { name: "Delete UI test fixture" }).click();
  await page.getByRole("button", { name: "Delete run", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "No runs yet" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Trash", exact: true }).click();
  await page.getByRole("button", { name: "Restore", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Trash is empty" }),
  ).toBeVisible();
  await page
    .getByRole("button", { name: /Past runs/ })
    .first()
    .click();
  await expect(
    page.getByRole("button", { name: /Open UI test fixture/ }),
  ).toBeVisible();
});

test("live progress fetches the final answer without a manual refresh", async ({
  page,
}) => {
  await setup(page);
  let done = false;
  await page.route("**/api/v1/experiments/run-1", (route) =>
    route.fulfill({
      json: done
        ? run
        : {
            ...run,
            state: "running",
            progress: 0,
            task_states: { running: 1 },
          },
    }),
  );
  await page.route("**/api/v1/experiments/run-1/results?*", (route) =>
    done ? route.fallback() : route.fulfill({ json: { items: [], total: 0 } }),
  );
  await page.goto("/?experiment=run-1");
  const progress = page.getByRole("progressbar");
  await expect(progress).toHaveAttribute("aria-valuenow", "0");
  await expect(page.getByText("No answers in this view")).toBeVisible();
  done = true;
  await expect(progress).toHaveCount(0);
  await expect(page.getByText(/1 of 1 tasks finished/)).toBeVisible();
  await expect(page.locator(".response>summary")).toBeVisible();
});
