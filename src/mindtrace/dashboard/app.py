from __future__ import annotations

import os
import uuid
from typing import Any

import httpx
import streamlit as st

API_URL = os.environ.get("MINDTRACE_API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT_SECONDS = 15.0

st.set_page_config(page_title="MindTrace", page_icon="🧪", layout="wide")
st.title("MindTrace")
st.caption("Local-first, reproducible model behavior experiments")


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
    items = list(page["items"])
    for offset in range(100, page["total"], 100):
        page = api_request("GET", path, params={"offset": offset, "limit": 100})
        if page is None:
            return None
        items.extend(page["items"])
    return items


def _refresh() -> None:
    st.session_state.pop("experiment_plan", None)
    st.rerun()


with st.sidebar:
    st.subheader("Connection")
    st.code(API_URL, language=None)
    st.caption("Start the API with `uv run mindtrace serve`.")
    st.caption("Start a worker with `uv run mindtrace worker start`.")
    if st.button("Refresh data"):
        _refresh()

status_column, model_column, dataset_column = st.columns(3)
status = api_request("GET", "/api/v1/system")
with status_column:
    st.subheader("System")
    if status is not None:
        st.metric("API", "Ready" if status["database"] == "available" else "Unavailable")
        st.write(f"Runtime: {status['runtime_version'] or 'not running'}")
        st.write(f"Worker lease active: {status['worker_active']}")

models = api_collection("/api/v1/models")
datasets = api_collection("/api/v1/datasets")
with model_column:
    st.subheader("Models")
    if models is not None:
        st.metric("Registered models", len(models))
    if st.button("Discover configured model directories"):
        discovered = api_request("POST", "/api/v1/models/discover")
        if discovered is not None:
            st.success(f"Discovery complete: {discovered['total']} registered models.")
            st.rerun()
    if models is not None:
        st.dataframe(
            [
                {
                    "ID": item["id"],
                    "Model": item["filename"],
                    "Architecture": item["architecture"],
                    "Compatibility": item["compatibility"],
                }
                for item in models
            ],
            width="stretch",
            hide_index=True,
        )
        if not models:
            st.info("No models are registered. Discover models using the button above.")
with dataset_column:
    st.subheader("Datasets")
    if datasets is not None:
        st.metric("Available dataset versions", len(datasets))
        st.dataframe(
            [
                {
                    "Dataset": f"{item['dataset_id']}@{item['version']}",
                    "Cases": item["case_count"],
                    "Source": item["source"],
                }
                for item in datasets
            ],
            width="stretch",
            hide_index=True,
        )
        if not datasets:
            st.info("No dataset versions are available. Import a dataset or use the bundled seed.")

planning_tab, dataset_tab, experiment_tab = st.tabs(
    ["Plan and submit", "Import dataset", "Experiment results"]
)

with planning_tab:
    st.subheader("Create an experiment")
    if datasets is None:
        st.info("Dataset versions could not be loaded. Resolve the API error before planning.")
    elif models is None:
        st.info("Models could not be loaded. Resolve the API error before planning.")
    elif not datasets:
        st.info("No dataset is available. Register one in the Import dataset tab.")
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
            experiment_name = st.text_input("Experiment name", value="Behavioral comparison")
            model_ids = st.multiselect(
                "Models",
                options=list(model_names),
                format_func=lambda model_id: model_names[model_id],
            )
            case_ids = st.multiselect("Cases", options=case_options, default=case_options[:1])
            seed = st.number_input("Root seed", min_value=0, value=42, step=1)
            repetitions = st.number_input("Repetitions", min_value=1, max_value=100, value=1)
            max_tokens = st.number_input("Maximum generated tokens", min_value=1, value=128)
            temperature = st.number_input(
                "Temperature",
                min_value=0.0,
                max_value=2.0,
                value=0.0,
                step=0.1,
            )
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
            st.json(prepared_plan["summary"])
            key = st.text_input(
                "Submission idempotency key",
                value=st.session_state.setdefault("idempotency_key", uuid.uuid4().hex),
            )
            if st.button("Submit planned experiment", type="primary"):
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
                    st.success(
                        f"Experiment {submission['experiment_id']} is {submission['state']}."
                    )

with dataset_tab:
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

with experiment_tab:
    st.subheader("Inspect, control, and export an experiment")
    experiment_id = st.text_input(
        "Experiment ID",
        value=st.session_state.get("experiment_id", ""),
    )
    if experiment_id:
        experiment = api_request("GET", f"/api/v1/experiments/{experiment_id}")
        if experiment is not None:
            left, right = st.columns(2)
            with left:
                st.metric("State", experiment["state"])
                st.progress(experiment["progress"])
                st.write(f"Task states: {experiment['task_states']}")
            with right:
                state = experiment["state"]
                if state in {"queued", "running"} and st.button("Pause"):
                    transition = api_request(
                        "POST",
                        f"/api/v1/experiments/{experiment_id}/pause",
                    )
                    if transition is not None:
                        st.rerun()
                if state == "paused" and st.button("Resume"):
                    transition = api_request(
                        "POST",
                        f"/api/v1/experiments/{experiment_id}/resume",
                    )
                    if transition is not None:
                        st.rerun()
                if state in {"queued", "running", "pausing", "paused"} and st.button("Cancel"):
                    transition = api_request(
                        "POST",
                        f"/api/v1/experiments/{experiment_id}/cancel",
                    )
                    if transition is not None:
                        st.rerun()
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
                        st.success(f"Replay {replay['experiment_id']} is {replay['state']}.")
                        st.rerun()
            results = api_collection(f"/api/v1/experiments/{experiment_id}/results")
            if results is not None:
                if results:
                    st.dataframe(results, width="stretch", hide_index=True)
                else:
                    st.info("No task results are available yet.")
            statistics = api_request(
                "GET",
                f"/api/v1/experiments/{experiment_id}/statistics",
            )
            if statistics is not None:
                with st.expander("Statistical summary"):
                    st.json(statistics)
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
                            mime=response.headers.get("content-type", "application/octet-stream"),
                        )
