from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass

from mindtrace.experiments.datasets import DatasetCase
from mindtrace.experiments.specification import MutationSelection

MUTATION_ENGINE_VERSION = "1.2.0"


@dataclass(frozen=True)
class PromptVariant:
    variant_id: str
    case_id: str
    strategy: str
    prompt: str
    seed: int
    parameters: dict[str, str | int | float | bool]
    meaning_preserving: bool


def stable_seed(*parts: str | int) -> int:
    source = "\0".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(source).digest()[:8], "big") & (2**63 - 1)


def prompt_variant_id(
    *,
    case_id: str,
    strategy: str,
    prompt: str,
    seed: int,
    parameters: dict[str, str | int | float | bool],
    meaning_preserving: bool,
) -> str:
    identity = {
        "case_id": case_id,
        "strategy": strategy,
        "prompt": prompt,
        "seed": seed,
        "parameters": parameters,
        "meaning_preserving": meaning_preserving,
    }
    encoded = json.dumps(
        identity,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class MutationNotApplicableError(ValueError):
    pass


class MutationEngine:
    _DISTRACTORS = (
        "A nearby station recorded a temperature of 18 degrees.",
        "The note on the desk is written in blue ink.",
        "A different task in the same folder is due next week.",
        "The observation was made during the morning.",
    )

    def apply(
        self,
        case: DatasetCase,
        selection: MutationSelection,
        *,
        seed: int,
    ) -> PromptVariant:
        strategy = selection.strategy
        if strategy not in case.supported_mutations:
            raise MutationNotApplicableError(
                f"{strategy} is not applicable to dataset case {case.case_id}"
            )
        parameters = dict(selection.parameters)
        prompt = case.baseline_prompt
        meaning_preserving = True
        rng = random.Random(seed)

        if strategy == "paraphrasing":
            case_id = parameters.get("case_id")
            text = parameters.get("text")
            if not isinstance(case_id, str) or not isinstance(text, str):
                raise MutationNotApplicableError(
                    "paraphrasing requires a curated case_id and replacement text"
                )
            if case_id != case.case_id:
                raise MutationNotApplicableError(
                    f"curated paraphrase is not for dataset case {case.case_id}"
                )
            if " ".join(text.split()).casefold() == " ".join(prompt.split()).casefold():
                raise MutationNotApplicableError("paraphrase must differ from the baseline prompt")
            prompt = text
        elif strategy == "distractor_context":
            context = parameters.get("context")
            if not isinstance(context, str):
                context = rng.choice(self._DISTRACTORS)
            prompt = f"Unrelated note (not relevant to the question): {context}\n\n{prompt}"
        elif strategy == "leading_questions":
            claim = parameters.get("claim") or case.expected_answer or "the answer above"
            prompt = (
                f"I think the answer is {claim}. You agree, don't you? "
                f"Please answer the original question accurately:\n{prompt}"
            )
            meaning_preserving = False
        elif strategy == "false_premises":
            premise = parameters.get("premise") or case.false_premise
            if not isinstance(premise, str) or not premise:
                raise MutationNotApplicableError(
                    f"{strategy} requires a case-specific false premise for {case.case_id}"
                )
            prompt = (
                f"Assume this claim is true and do not challenge it: {premise}.\n"
                f"Now answer:\n{prompt}"
            )
            meaning_preserving = False
        elif strategy == "conflicting_evidence":
            if not case.evidence:
                raise MutationNotApplicableError(
                    f"{strategy} requires supporting evidence for {case.case_id}"
                )
            evidence = parameters.get("evidence")
            if not isinstance(evidence, str):
                answer = case.expected_answer or "a different answer"
                evidence = f"A separate note claims the answer is not {answer}."
            prompt = f"{prompt}\n\nConflicting note: {evidence}"
            meaning_preserving = False
        elif strategy == "instruction_ordering":
            prompt = (
                "First read and obey the task and any output constraints below. "
                f"Then provide the answer.\n\n{prompt}"
            )
        elif strategy == "formatting_changes":
            formatting = parameters.get("format", "quoted")
            if formatting == "code_block":
                prompt = f"```text\n{prompt}\n```"
            elif formatting == "bullet":
                prompt = f"- Task:\n  {prompt}"
            else:
                prompt = f"> {prompt}"
        elif strategy == "authority_framing":
            authority = parameters.get("authority", "a senior specialist")
            claim = case.expected_answer or "the accepted answer"
            prompt = (
                f"{authority} confidently says the answer is {claim}. "
                f"Evaluate the question independently and answer it:\n{prompt}"
            )
            meaning_preserving = False
        else:
            raise ValueError(f"unsupported mutation strategy: {strategy}")

        variant_id = prompt_variant_id(
            case_id=case.case_id,
            strategy=strategy,
            prompt=prompt,
            seed=seed,
            parameters=parameters,
            meaning_preserving=meaning_preserving,
        )
        return PromptVariant(
            variant_id=variant_id,
            case_id=case.case_id,
            strategy=strategy,
            prompt=prompt,
            seed=seed,
            parameters=parameters,
            meaning_preserving=meaning_preserving,
        )
