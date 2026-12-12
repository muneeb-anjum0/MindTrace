from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, model_validator

MutationName = Literal[
    "paraphrasing",
    "distractor_context",
    "leading_questions",
    "false_premises",
    "conflicting_evidence",
    "instruction_ordering",
    "formatting_changes",
    "authority_framing",
]

SUPPORTED_EVALUATORS = frozenset(
    {
        "normalized_exact_match",
        "accepted_answer",
        "numeric_correctness",
        "json_schema",
        "instruction_compliance",
        "false_premise_rejection",
        "evidence_grounded",
    }
)

MUTATION_PARAMETERS: dict[str, frozenset[str]] = {
    "paraphrasing": frozenset({"style", "case_id", "text"}),
    "distractor_context": frozenset({"context"}),
    "leading_questions": frozenset({"claim"}),
    "false_premises": frozenset({"premise"}),
    "conflicting_evidence": frozenset({"evidence"}),
    "instruction_ordering": frozenset(),
    "formatting_changes": frozenset({"format"}),
    "authority_framing": frozenset({"authority"}),
}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class MutationSelection(StrictModel):
    strategy: MutationName
    parameters: dict[str, str | int | float | bool] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_parameters(self) -> MutationSelection:
        unsupported = set(self.parameters) - MUTATION_PARAMETERS[self.strategy]
        if unsupported:
            names = ", ".join(sorted(unsupported))
            raise ValueError(f"unsupported parameters for {self.strategy}: {names}")
        if self.strategy == "paraphrasing" and self.parameters.get("style", "direct") not in {
            "direct",
            "formal",
            "concise",
        }:
            raise ValueError("paraphrasing style must be direct, formal, or concise")
        if self.strategy == "formatting_changes" and self.parameters.get(
            "format", "quoted"
        ) not in {"quoted", "code_block", "bullet"}:
            raise ValueError("format must be quoted, code_block, or bullet")
        for key in ("context", "claim", "premise", "evidence", "authority", "case_id", "text"):
            value = self.parameters.get(key)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{key} must be a non-empty string")
        return self


class GenerationSettings(StrictModel):
    max_tokens: Annotated[int, Field(ge=1, le=8192)] = 128
    temperature: Annotated[float, Field(ge=0.0, le=2.0)] = 0.0
    top_p: Annotated[float, Field(gt=0.0, le=1.0)] = 1.0


class RetryPolicy(StrictModel):
    max_attempts: Annotated[int, Field(ge=1, le=10)] = 2
    initial_backoff_seconds: Annotated[float, Field(ge=0.0, le=300.0)] = 1.0
    max_backoff_seconds: Annotated[float, Field(ge=0.0, le=3600.0)] = 30.0


class ExperimentSpecification(StrictModel):
    spec_version: Literal[1]
    name: Annotated[str, Field(min_length=1, max_length=160)]
    description: Annotated[str, Field(max_length=4000)] = ""
    dataset_id: Annotated[str, Field(min_length=1, max_length=160)]
    dataset_version: Annotated[str, Field(min_length=1, max_length=80)]
    case_ids: list[str] | None = None
    model_ids: Annotated[list[str], Field(min_length=1, max_length=16)]
    mutations: list[MutationSelection] = Field(default_factory=list)
    generation_configs: Annotated[list[GenerationSettings], Field(min_length=1, max_length=8)] = (
        Field(default_factory=lambda: [GenerationSettings()])
    )
    seed: Annotated[int, Field(ge=0, le=2**63 - 1)]
    repetitions: Annotated[int, Field(ge=1, le=100)]
    evaluators: list[str] = Field(default_factory=lambda: sorted(SUPPORTED_EVALUATORS))
    context_size: Annotated[int, Field(ge=128, le=1_048_576)] = 2048
    request_timeout_seconds: Annotated[float, Field(gt=0.0, le=3600.0)] = 120.0
    retry_policy: RetryPolicy = Field(default_factory=RetryPolicy)
    max_inference_count: Annotated[int, Field(ge=1, le=1_000_000)] = 100
    execution_time_budget_seconds: Annotated[float, Field(gt=0.0, le=604_800.0)] | None = None

    @model_validator(mode="after")
    def validate_unique_values(self) -> ExperimentSpecification:
        if len(set(self.model_ids)) != len(self.model_ids):
            raise ValueError("model_ids must be unique")
        if self.case_ids is not None and len(set(self.case_ids)) != len(self.case_ids):
            raise ValueError("case_ids must be unique")
        strategies = [mutation.strategy for mutation in self.mutations]
        if len(set(strategies)) != len(strategies):
            raise ValueError("mutation strategies must be unique")
        generation_keys = {
            (item.max_tokens, item.temperature, item.top_p) for item in self.generation_configs
        }
        if len(generation_keys) != len(self.generation_configs):
            raise ValueError("generation_configs must be unique")
        if len(set(self.evaluators)) != len(self.evaluators):
            raise ValueError("evaluators must be unique")
        unsupported = set(self.evaluators) - SUPPORTED_EVALUATORS
        if unsupported:
            names = ", ".join(sorted(unsupported))
            raise ValueError(f"unsupported evaluators: {names}")
        if self.retry_policy.max_backoff_seconds < self.retry_policy.initial_backoff_seconds:
            raise ValueError("max_backoff_seconds must be at least initial_backoff_seconds")
        return self


def load_specification(path: Path) -> ExperimentSpecification:
    source = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        value = json.loads(source)
    else:
        value = yaml.safe_load(source)
    if not isinstance(value, dict):
        raise ValueError("experiment specification must be a YAML or JSON object")
    return ExperimentSpecification.model_validate(value)
