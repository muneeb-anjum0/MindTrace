# Dashboard screenshot gallery

## Current dashboard

The current dashboard has eight workspaces: Overview, Model Lab, Dataset
Explorer, Experiment Studio, Live Runs, Analysis, Response Explorer, and
Exports & Replay. Real-browser acceptance captures were inspected at the
`d01fe19` milestone using synthetic local fixtures. Synthetic responses and
fixture timings are not actual model benchmark results.

The captures were viewed during testing but were not saved to the repository.
The later export attempt was blocked by the browser security policy. Screenshots
for all eight current pages still need to be added; the images below show the
older interface.

## Historical dashboard

These are historical captures of the real dashboard and a small local experiment. They illustrate available controls and recorded outcomes, not a benchmark or evidence of general model quality. Identifiers are experiment and model IDs. For the statistical definitions and limitations, see [statistical methodology](statistical-methodology.md).

![Historical dark dashboard showing model registry and dataset summary](screenshots/dashboard-overview.png)

The historical registry contains a `verified-gpu` label inferred from requested
settings. It is not evidence of actual GPU offload. Current direct inference
records generic compatibility instead.

![Historical experiment builder showing selected models, cases and generation settings](screenshots/experiment-builder.png)

The original builder before the eight-workspace redesign.

![Completed experiment with task status, outcomes, replay and export controls](screenshots/experiment-results.png)

A completed run with task outcomes and lifecycle, replay and export controls.

![Table comparing original and executed prompts, expected answers and model responses](screenshots/model-responses.png)

Response inspection displays exact prompts and answers. In this historical example, the correct arithmetic working `18 - 9 = 9` was marked ambiguous because it contains multiple numbers.

![Expanded statistical summary showing outcome counts and evaluation coverage](screenshots/statistical-summary-01.png)

A group summary distinguishes evaluation coverage from accuracy, with unavailable estimates shown as null.

![Matched cross-model comparison with two cases and adjusted sign-test results](screenshots/statistical-summary-02.png)

Matched model comparisons on two cases have very limited evidential value. In particular, an interval with identical endpoints is not proof of certainty.

![Export format selector and prepare and download buttons](screenshots/download-export.png)

The dashboard prepares a JSON, CSV or Markdown export for download.
