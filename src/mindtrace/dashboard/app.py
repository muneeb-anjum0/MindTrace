from __future__ import annotations

import os
import uuid
from typing import Any

import httpx
import plotly.express as px  # type: ignore[import-untyped]
import streamlit as st

from mindtrace.dashboard.presentation import identity, masthead, scientific_chart

API_URL = os.environ.get("MINDTRACE_API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT_SECONDS = 15.0
st.set_page_config(page_title="MindTrace • Research desk", layout="wide")
identity()


def api_request(method: str, path: str, **kwargs: Any) -> Any | None:
    try:
        response = httpx.request(
            method,
            f"{API_URL}{path}",
            timeout=TIMEOUT_SECONDS,
            **kwargs,
        )
    except httpx.RequestError as exc:
        st.error(f"MindTrace API is unavailable at {API_URL}: {exc}")
        return None
    if response.is_error:
        try:
            body = response.json()
            message = body.get("error", {}).get("message", response.text)
        except ValueError:
            message = response.text
        st.error(f"API request failed ({response.status_code}): {message}")
        return None
    if not response.content:
        return {}
    try:
        return response.json()
    except ValueError:
        st.error("MindTrace API returned an invalid JSON response.")
        return None


def api_collection(path: str) -> list[dict[str, Any]] | None:
    page = api_request("GET", path, params={"offset": 0, "limit": 100})
    if page is None:
        return None
    if (
        not isinstance(page, dict)
        or not isinstance(page.get("items"), list)
        or not isinstance(page.get("total"), int)
    ):
        st.error("MindTrace API returned an invalid collection response.")
        return None
    items = list(page["items"])
    for offset in range(100, page["total"], 100):
        page = api_request("GET", path, params={"offset": offset, "limit": 100})
        if page is None:
            return None
        if not isinstance(page, dict) or not isinstance(page.get("items"), list):
            st.error("MindTrace API returned an invalid collection response.")
            return None
        items.extend(page["items"])
    return items


def _refresh() -> None:
    st.session_state.pop("experiment_plan", None)
    st.rerun()


PAGES = [
    "Overview",
    "Model Lab",
    "Dataset Explorer",
    "Experiment Studio",
    "Live Runs",
    "Analysis",
    "Response Explorer",
    "Exports & Replay",
]
DESCRIPTIONS = [
    "A field notebook for controlled model-behavior research.",
    "Inspect identities before interpreting behavior.",
    "Curated questions. Versioned ground truth. Inspect before you run.",
    "Choose a dataset, models and settings. Review the backend plan before submission.",
    "Execution progress is separate from answer correctness. Refresh to observe changes.",
    "Read the evidence, including exclusions and uncertainty.",
    "Follow an answer from its original prompt to its recorded evaluation.",
    "Carry the evidence forward. Export records or queue a checked replay.",
]
if "next_workspace" in st.session_state:
    st.session_state["workspace"] = st.session_state.pop("next_workspace")
with st.sidebar:
    st.markdown("## MINDTRACE\n**RESEARCH DESK / v0.1**")
    view = st.radio("Workspace", PAGES, key="workspace", label_visibility="collapsed")
    st.divider()
    if st.button("Refresh data", width="stretch"):
        st.rerun()
    with st.expander("Connection"):
        st.code(API_URL, language=None)
        st.caption("Local API • single user")

masthead(PAGES.index(view) + 1, view, DESCRIPTIONS[PAGES.index(view)])
models = (
    api_collection("/api/v1/models")
    if view in {"Overview", "Model Lab", "Experiment Studio"}
    else None
)
datasets = (
    api_collection("/api/v1/datasets")
    if view in {"Overview", "Dataset Explorer", "Experiment Studio"}
    else None
)

if view == "Overview":
    status = api_request("GET", "/api/v1/system")
    with st.container(key="scoreboard"):
        a, b, c, d = st.columns(4)
        a.metric(
            "API", "Ready" if status and status.get("database") == "available" else "Unavailable"
        )
        b.metric(
            "Worker lease",
            ("Active" if status["worker_active"] else "Inactive")
            if status is not None and isinstance(status.get("worker_active"), bool)
            else "Unknown",
        )
        c.metric("Registered models", len(models) if models is not None else "Unavailable")
        d.metric("Dataset versions", len(datasets) if datasets is not None else "Unavailable")
    main, note = st.columns([3, 1], gap="large")
    with main:
        st.subheader("Latest in the notebook")
        recent = api_collection("/api/v1/experiments")
        if recent:
            st.dataframe(recent, hide_index=True, width="stretch")
        else:
            st.info("No recent experiments available.")
    with note, st.container(key="notebook"):
        st.subheader("Start a study")
        st.write("Define the question. Inspect the data. Keep the evidence.")
        if st.button("Create experiment"):
            st.session_state["next_workspace"] = "Experiment Studio"
            st.rerun()
        if st.button("Inspect a run"):
            st.session_state["next_workspace"] = "Live Runs"
            st.rerun()
        st.caption("Runtime identity")
        st.code(
            str(status.get("runtime_version") or "Not reported") if status else "Unavailable",
            language=None,
        )
    if models == []:
        st.info("No models are registered. Open Model Lab to discover models.")
    if datasets == []:
        st.info("No dataset is available. Open Dataset Explorer to import one.")

if view == "Model Lab":
    heading, discovery_action = st.columns([3, 2])
    heading.subheader("Local model registry")
    if discovery_action.button("Discover configured model directories", width="stretch"):
        discovered = api_request("POST", "/api/v1/models/discover")
        if discovered is not None:
            st.success(f"Discovery complete: {discovered.get('total', 0)} registered models.")
            st.rerun()
    query = st.text_input("Search models", placeholder="Filename, architecture or fingerprint")
    if models is None:
        st.info("Models could not be loaded. Resolve the API error before discovery.")
    elif not models:
        st.info("No models are registered. Discover models using the button above.")
    else:
        rows = [
            {
                "Model": m.get("filename"),
                "Architecture": m.get("architecture"),
                "Quantization": m.get("quantization"),
                "Compatibility": m.get("compatibility"),
                "Fingerprint": m.get("fingerprint"),
                "ID": m.get("id"),
            }
            for m in models
            if query.casefold() in str(m).casefold()
        ]
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption(
            "Compatibility records do not establish actual GPU execution. Click column "
            "headings to sort."
        )

if view == "Dataset Explorer":
    if datasets:
        options = {f"{d['dataset_id']}@{d['version']}": d for d in datasets}
        selection = st.selectbox("Dataset version", list(options))
        chosen = options[selection]
        detail = api_request(
            "GET",
            f"/api/v1/datasets/{chosen['dataset_id']}/{chosen['version']}",
            params={"offset": 0, "limit": 100},
        )
        if detail:
            left, right = st.columns([1, 3])
            left.metric("Cases in snapshot", detail.get("case_count", "Unavailable"))
            cases = list(detail.get("cases", []))
            for offset in range(100, detail.get("case_count", 0), 100):
                page = api_request(
                    "GET",
                    f"/api/v1/datasets/{chosen['dataset_id']}/{chosen['version']}",
                    params={"offset": offset, "limit": 100},
                )
                if page is None:
                    st.warning("Some case previews could not be loaded.")
                    break
                cases.extend(page.get("cases", []))
            category = right.selectbox(
                "Category", ["All"] + sorted({str(c.get("category")) for c in cases})
            )
            query = right.text_input("Search cases")
            st.dataframe(
                [
                    c
                    for c in cases
                    if (category == "All" or c.get("category") == category)
                    and query.casefold() in str(c).casefold()
                ],
                hide_index=True,
                width="stretch",
            )
    elif datasets is None:
        st.info("Dataset versions could not be loaded. Resolve the API error before import.")
    else:
        st.info("No dataset versions are available. Import a snapshot below.")

    st.subheader("Validate and import a JSONL dataset snapshot")
    with st.form("dataset-import-form"):
        dataset_id = st.text_input("Dataset ID")
        dataset_version = st.text_input("Version")
        dataset_jsonl = st.text_area("JSONL content", height=250)
        validate_clicked = st.form_submit_button("Validate JSONL")
        import_clicked = st.form_submit_button("Import validated JSONL")
    if validate_clicked or import_clicked:
        dataset_payload = {
            "dataset_id": dataset_id,
            "version": dataset_version,
            "jsonl": dataset_jsonl,
        }
        endpoint = "/api/v1/datasets/import" if import_clicked else "/api/v1/datasets/validate"
        result = api_request("POST", endpoint, json=dataset_payload)
        if result is not None:
            st.success(f"{result['dataset_id']}@{result['version']}: {result['case_count']} cases.")
            if import_clicked:
                st.rerun()


if view == "Experiment Studio":
    st.subheader("Create an experiment")
    if datasets is None:
        st.info("Dataset versions could not be loaded. Resolve the API error before planning.")
    elif models is None:
        st.info("Models could not be loaded. Resolve the API error before planning.")
    elif not datasets:
        st.info("No dataset is available. Import one in Dataset Explorer.")
    elif not models:
        st.info("No models are registered. Discover models using the button above.")
    else:
        model_names = {item["id"]: item["filename"] for item in models}
        dataset_options = [
            (item["dataset_id"], item["version"], f"{item['dataset_id']}@{item['version']}")
            for item in datasets
        ]
        selected_dataset = st.selectbox(
            "Dataset version",
            dataset_options,
            format_func=lambda item: item[2],
        )
        dataset_detail = api_request(
            "GET",
            f"/api/v1/datasets/{selected_dataset[0]}/{selected_dataset[1]}",
            params={"offset": 0, "limit": 100},
        )
        dataset_cases = list(dataset_detail["cases"]) if dataset_detail is not None else []
        if dataset_detail is not None:
            for offset in range(100, dataset_detail["case_count"], 100):
                page = api_request(
                    "GET",
                    f"/api/v1/datasets/{selected_dataset[0]}/{selected_dataset[1]}",
                    params={"offset": offset, "limit": 100},
                )
                if page is None:
                    break
                dataset_cases.extend(page["cases"])
        case_options = [case["case_id"] for case in dataset_cases]
        with st.form("experiment-form"):
            st.subheader("01 / Name the study")
            experiment_name = st.text_input("Experiment name", value="Behavioral comparison")
            st.subheader("02 / Select models and cases")
            model_ids = st.multiselect(
                "Models",
                options=list(model_names),
                format_func=lambda model_id: model_names[model_id],
            )
            case_ids = st.multiselect("Cases", options=case_options, default=case_options[:1])
            st.subheader("03 / Control generation")
            generation_left, generation_right = st.columns(2)
            seed = generation_left.number_input("Root seed", min_value=0, value=42, step=1)
            repetitions = generation_right.number_input(
                "Repetitions", min_value=1, max_value=100, value=1
            )
            max_tokens = generation_left.number_input(
                "Maximum generated tokens", min_value=1, value=128
            )
            temperature = generation_right.number_input(
                "Temperature",
                min_value=0.0,
                max_value=2.0,
                value=0.0,
                step=0.1,
            )
            st.subheader("04 / Bound the workload")
            max_inferences = st.number_input(
                "Maximum inference workload",
                min_value=1,
                max_value=1_000_000,
                value=100,
            )
            approve_over_budget = st.checkbox("Approve workload above configured budget")
            plan_clicked = st.form_submit_button("Plan experiment")
        if plan_clicked:
            specification = {
                "spec_version": 1,
                "name": experiment_name,
                "dataset_id": selected_dataset[0],
                "dataset_version": selected_dataset[1],
                "case_ids": case_ids,
                "model_ids": model_ids,
                "seed": seed,
                "repetitions": repetitions,
                "generation_configs": [
                    {
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                        "top_p": 1.0,
                    }
                ],
                "max_inference_count": max_inferences,
            }
            plan = api_request(
                "POST",
                "/api/v1/experiments/plan",
                json={
                    "specification": specification,
                    "approve_over_budget": approve_over_budget,
                },
            )
            if plan is not None:
                st.session_state["experiment_plan"] = {
                    "specification": specification,
                    "approve_over_budget": approve_over_budget,
                    "summary": plan,
                }
        prepared_plan = st.session_state.get("experiment_plan")
        if prepared_plan is not None:
            st.subheader("05 / Review and submit")
            st.metric(
                "Backend-planned inference tasks",
                prepared_plan["summary"].get("planned_inference_count", "Unavailable"),
            )
            with st.expander("Full backend plan"):
                st.json(prepared_plan["summary"])
            key = st.text_input(
                "Submission idempotency key",
                value=st.session_state.setdefault("idempotency_key", uuid.uuid4().hex),
            )
            if st.button("Submit planned experiment", type="secondary"):
                submission = api_request(
                    "POST",
                    "/api/v1/experiments",
                    headers={"Idempotency-Key": key},
                    json={
                        "specification": prepared_plan["specification"],
                        "approve_over_budget": prepared_plan["approve_over_budget"],
                    },
                )
                if submission is not None:
                    st.session_state["experiment_id"] = submission["experiment_id"]
                    st.session_state["idempotency_key"] = uuid.uuid4().hex
                    st.session_state.pop("experiment_plan", None)
                    st.session_state["next_workspace"] = "Live Runs"
                    st.rerun()


if view in {"Live Runs", "Analysis", "Response Explorer", "Exports & Replay"}:
    with st.container(key="workbench"):
        experiment_id = st.text_input(
            "Experiment ID", value=st.session_state.get("experiment_id", "")
        )
        if experiment_id:
            st.session_state["experiment_id"] = experiment_id
            experiment = api_request("GET", f"/api/v1/experiments/{experiment_id}")
            st.code(experiment_id, language=None)
        else:
            experiment = None
            st.info("Enter an experiment ID from Overview to open its evidence.")
    if experiment is not None:
        st.subheader(str(experiment.get("name", "Experiment")))
        if view == "Live Runs":
            with st.container(key="scoreboard"):
                state, progress, worker = st.columns([2, 1, 2])
                state.metric("Execution state", experiment["state"])
                progress.metric("Progress", f"{experiment['progress']:.0%}")
                status = api_request("GET", "/api/v1/system")
                worker.metric(
                    "Worker lease",
                    ("Active" if status["worker_active"] else "Inactive")
                    if status is not None and isinstance(status.get("worker_active"), bool)
                    else "Unknown",
                )
            st.progress(experiment["progress"])
            st.dataframe(
                [{"State": k, "Tasks": v} for k, v in experiment["task_states"].items()],
                hide_index=True,
            )
            st.caption("Pause and cancellation are cooperative. Active inference can finish first.")
            for col, action, allowed in zip(
                st.columns(3),
                ["pause", "resume", "cancel"],
                [{"queued", "running"}, {"paused"}, {"queued", "running", "paused", "pausing"}],
                strict=True,
            ):
                if col.button(
                    action.title(), disabled=experiment["state"] not in allowed, width="stretch"
                ):
                    if (
                        api_request("POST", f"/api/v1/experiments/{experiment_id}/{action}")
                        is not None
                    ):
                        st.rerun()
            results = api_collection(f"/api/v1/experiments/{experiment_id}/results")
            if results:
                st.subheader("Recent outcomes")
                st.dataframe(
                    [
                        {k: r.get(k) for k in ["case_id", "model_id", "state", "outcome"]}
                        for r in results[-20:]
                    ],
                    hide_index=True,
                )
            else:
                st.info("No task results are available yet.")

        if view == "Analysis":
            statistics = api_request("GET", f"/api/v1/experiments/{experiment_id}/statistics")
            st.caption(
                "Accuracy uses correct and incorrect answers only, averaged by case. "
                "Coverage includes all evaluator outcomes. "
                "Execution success does not imply correctness."
            )
            if statistics:
                groups = [{"Group": k, **v} for k, v in statistics.get("groups", {}).items()]
                valid = [g for g in groups if g.get("accuracy") is not None]
                if valid:
                    for g in valid:
                        g["upper_error"] = (
                            g["accuracy_ci_upper"] - g["accuracy"]
                            if g.get("accuracy_ci_upper") is not None
                            else None
                        )
                        g["lower_error"] = (
                            g["accuracy"] - g["accuracy_ci_lower"]
                            if g.get("accuracy_ci_lower") is not None
                            else None
                        )
                    scientific_chart(
                        px.bar(
                            valid,
                            x="accuracy",
                            y="Group",
                            orientation="h",
                            error_x="upper_error",
                            error_x_minus="lower_error",
                            range_x=[0, 1],
                            title="Accuracy • case-cluster intervals where available",
                            color_discrete_sequence=["#A51F2C"],
                        )
                    )
                else:
                    st.info("Insufficient evidence")
                if groups:
                    left, right = st.columns([3, 2])
                    with left:
                        coverage = [g for g in groups if g.get("coverage") is not None]
                        if coverage:
                            scientific_chart(
                                px.bar(
                                    coverage,
                                    x="Group",
                                    y="coverage",
                                    range_y=[0, 1],
                                    title="Evaluation coverage",
                                    color_discrete_sequence=["#457B9D"],
                                )
                            )
                    with right:
                        counts = [
                            {"Outcome": key, "Tasks": sum(g.get(key, 0) for g in groups)}
                            for key in [
                                "correct",
                                "incorrect",
                                "ambiguous",
                                "unparseable",
                                "unsupported",
                                "errors",
                            ]
                        ]
                        scientific_chart(
                            px.bar(
                                counts,
                                x="Tasks",
                                y="Outcome",
                                orientation="h",
                                title="Outcomes and execution errors",
                                color_discrete_sequence=["#171717"],
                            )
                        )
                    st.dataframe(groups, hide_index=True, width="stretch")
                comparisons = statistics.get("model_comparisons", [])
                st.subheader("Matched model evidence")
                if comparisons:
                    st.dataframe(comparisons, hide_index=True)
                else:
                    st.info("Insufficient evidence for matched model comparison.")
                st.caption(
                    "Null intervals mean insufficient evidence. Even intervals with identical "
                    "endpoints can be uninformative with tiny samples."
                )
                with st.expander("Statistical summary • advanced"):
                    st.json(statistics)

        if view == "Response Explorer":
            results = api_collection(f"/api/v1/experiments/{experiment_id}/results")
            if results:
                filtered = results
                for column, label in zip(
                    st.columns(4), ["model_id", "category", "strategy", "outcome"], strict=True
                ):
                    choice = column.selectbox(
                        label.replace("_", " ").title(),
                        ["All"] + sorted({str(r.get(label)) for r in results}),
                    )
                    if choice != "All":
                        filtered = [r for r in filtered if str(r.get(label)) == choice]
                if filtered:
                    selected = st.selectbox(
                        "Result",
                        range(len(filtered)),
                        format_func=lambda i: (
                            str(filtered[i].get("case_id"))
                            + " / "
                            + str(filtered[i].get("model_id"))
                        ),
                    )
                    row = filtered[selected]
                    original, executed = st.columns(2)
                    original.text_area(
                        "Original prompt", str(row.get("original_prompt", "")), height=160
                    )
                    executed.text_area(
                        "Executed prompt", str(row.get("executed_prompt", "")), height=160
                    )
                    st.text_area("Full model response", str(row.get("response") or ""), height=240)
                    answer, evidence = st.columns([2, 3])
                    answer.write(
                        {
                            k: row.get(k)
                            for k in [
                                "expected_answer",
                                "accepted_answers",
                                "extracted_answer",
                                "outcome",
                            ]
                        }
                    )
                    evidence.write(
                        {
                            k: row.get(k)
                            for k in ["details", "evidence", "duration_seconds", "error_message"]
                        }
                    )
                else:
                    st.info("No matching results.")
            else:
                st.info("No task results are available yet.")

        if view == "Exports & Replay":
            export, replay_panel = st.columns([3, 2], gap="large")
            with export:
                st.subheader("Take the record with you")
                export_format = st.selectbox("Export format", ["json", "csv", "markdown"])
                if st.button("Prepare export"):
                    try:
                        response = httpx.get(
                            f"{API_URL}/api/v1/experiments/{experiment_id}/export",
                            params={"format": export_format},
                            timeout=TIMEOUT_SECONDS,
                        )
                    except httpx.RequestError as exc:
                        st.error(f"Export request failed: {exc}")
                    else:
                        if response.is_error:
                            st.error(f"Export failed ({response.status_code}): {response.text}")
                        else:
                            st.download_button(
                                "Download export",
                                data=response.content,
                                file_name=f"mindtrace-{experiment_id}.{export_format}",
                                mime=response.headers.get(
                                    "content-type", "application/octet-stream"
                                ),
                            )
                with st.expander("Reproducibility manifest"):
                    if experiment["state"] in {
                        "completed",
                        "completed_with_errors",
                        "cancelled",
                        "failed",
                    }:
                        manifest = api_request(
                            "GET", f"/api/v1/experiments/{experiment_id}/manifest"
                        )
                        if manifest is not None:
                            st.json(manifest)
                    else:
                        st.info("The immutable manifest is available after a terminal state.")
            with replay_panel, st.container(key="notebook"):
                st.subheader("Repeat the question")
                st.write(
                    "Replay checks model fingerprints and methodology compatibility before "
                    "queuing work."
                )
                replay_key = st.text_input(
                    "Replay idempotency key",
                    value=st.session_state.setdefault("replay_idempotency_key", uuid.uuid4().hex),
                )
                if st.button("Replay experiment"):
                    replay = api_request(
                        "POST",
                        f"/api/v1/experiments/{experiment_id}/replay",
                        headers={"Idempotency-Key": replay_key},
                    )
                    if replay is not None:
                        st.session_state["experiment_id"] = replay["experiment_id"]
                        st.session_state["replay_idempotency_key"] = uuid.uuid4().hex
                        st.session_state["next_workspace"] = "Live Runs"
                        st.rerun()
                st.caption(
                    "A manifest records inputs and provenance; it does not guarantee "
                    "deterministic GPU output."
                )
