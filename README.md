# MindTrace

Compare local GGUF language models on the same questions and prompt variations. MindTrace saves settings, responses and scores for each run.

![MindTrace model and question selection](docs/screenshots/mindtrace-workspace.png)

## What MindTrace helps you find out

```mermaid
flowchart TD
    Input["Choose local models, a shared set of questions and optional prompt variations"]
    Test["Run the experiment and save the exact prompts, settings, answers and scores"]

    Input --> Test
    Test --> Models["Compare models on matched questions"]
    Test --> Prompts["Compare original and changed prompts"]
    Test --> Evidence["Inspect individual answers and scoring outcomes"]

    Models --> Choose["Choose a model for the kinds of questions you ask"]
    Prompts --> Robust["Find wording changes that make answers less reliable"]
    Evidence --> Diagnose["See whether a model was wrong, unclear or gave no final answer"]

    classDef outcome fill:#44266c,stroke:#a979e1,color:#fff
    class Choose,Robust,Diagnose outcome
```

Use it to make a model choice based on your own questions, check whether a prompt edit helps, or investigate a surprising score. The saved run gives you the evidence behind the comparison.

## Quick start

Install [uv](https://docs.astral.sh/uv/) for Python dependency management, plus Node.js and npm for the dashboard. On Linux, from the repository root

```bash
uv sync --locked
npm ci --prefix frontend && npm run build --prefix frontend
cp -n .env.example .env
```

Set `MINDTRACE_MODEL_DIRS` in `.env` to your GGUF directory and configure `MINDTRACE_LLAMA_SERVER_BINARY` to your llama.cpp server executable. Then start everything

```bash
uv run python scripts/start-local.py
```

Open http://127.0.0.1:8501. Select models and questions, review the settings, and start a run. The launcher applies migrations and starts the API, worker and dashboard. Real inference requires a compatible llama.cpp runtime and local model files.

## What you get

| Example question | Expected answer |
| --- | --- |
| What is the chemical formula for water? | H2O |
| Which planet is called the Red Planet? | Mars |

The included `datasets/seed/core-v1.jsonl` provides starter questions. Compare results by model and inspect individual answers in Results. Accuracy excludes answers that cannot be scored clearly.

## How a run works

In **New test**, choose local models, questions and optional prompt variations. MindTrace plans which prompts each model will receive and saves the settings before inference starts.

```mermaid
flowchart TD
    Setup["Choose models, questions and settings"]
    Plan["Build the schedule with exact prompts and seeds"]
    Queue[("SQLite queue and run records")]
    Worker["Worker claims tasks within available inference capacity"]
    Runtime["llama.cpp generates an answer with the selected GGUF model"]
    Save["Save the response and evaluate it against the question"]
    Results["Results shows progress, answers and scores"]

    Setup --> Plan --> Queue
    Queue -->|Claim queued work| Worker
    Worker --> Runtime --> Save
    Save -->|Record outcomes| Queue
    Queue -->|Read through FastAPI| Results

    classDef user fill:#44266c,stroke:#a979e1,color:#fff
    class Setup,Results user
```

React provides the interface. FastAPI accepts the run and serves its results while the Python worker handles inference in the background. Saving responses before evaluation lets the worker reuse them when evaluation needs a retry.

## What the comparison tells you

For example, compare two models on the same set of questions, then see whether rephrasing changes a model’s answers. Each comparison uses cases that can be matched under compatible run settings.

```mermaid
flowchart TD
    Cases["Same questions with expected answers"]
    Base["Original prompts"]
    Variant["Optional variations, such as rephrasing"]
    Answers["Save the exact prompts and model answers"]
    Score["Evaluate each answer"]
    Accuracy["Accuracy uses correct and incorrect outcomes"]
    Coverage["Coverage shows how many planned tasks received an evaluation"]
    Pair["Match comparable observations on the same cases"]
    Compare["Compare models or measure the effect of a prompt change"]
    Inspect["Open an answer to see the exact prompt, response and outcome"]

    Cases --> Base & Variant
    Base & Variant --> Answers --> Score
    Score --> Accuracy & Coverage & Pair
    Pair --> Compare
    Score --> Inspect

    classDef takeaway fill:#44266c,stroke:#a979e1,color:#fff
    class Compare,Inspect takeaway
```

An ambiguous or unparseable answer counts toward evaluation coverage but is excluded from accuracy. Read the score alongside coverage, exclusions and the number of matched cases.

## More

- [Setup and CLI](docs/README.md)
- [Scoring methodology](docs/statistical-methodology.md)
- [Benchmarks and hardware](docs/benchmarks.md)
- [Architecture and recovery](docs/architecture.md)
- [API and dashboard](docs/api-and-dashboard.md)

Keep services on loopback and use trusted model files. The local API has no authentication.

Licensed under [GPL-3.0-only](LICENSE).
