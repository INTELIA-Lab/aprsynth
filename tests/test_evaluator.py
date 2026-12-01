import json
from pathlib import Path

from aprsynth.evaluator import EvaluationInput, evaluate_one
from aprsynth.models import GeneratedSample, GenerationConfig

CONFIG = GenerationConfig(
    models=[{"name": "generator"}],
    evaluators=[{"name": "evaluator"}],
    evaluation={"max_retries": 1},
)
SCORES = {
    "correctness": 9,
    "code_quality": 8,
    "security": 7,
    "performance": 6,
    "completeness": 5,
}
SAMPLE = GeneratedSample(
    sample_id="sample",
    run_id="run",
    prompt_version="version",
    resolved_description="description",
    generated_output={"buggy_code": "a\nb", "fixed_code": "a\nc"},
    metadata={
        "model": "generator",
        "temperature": 0.7,
        "attempt": 1,
        "created_at": "now",
        "language": "Python",
        "bug": "bug",
    },
    validation={"valid": True},
)


class FakeClient:
    def __init__(self, *responses):
        self.responses = list(responses)

    def chat(self, messages, **options):
        return self.responses.pop(0)


def evaluate(*responses):
    item = EvaluationInput(sample=SAMPLE, source_path=Path("samples.jsonl"))
    return evaluate_one(item, CONFIG.evaluators[0], CONFIG, FakeClient(*responses))


def test_invalid_response_is_retried():
    record = evaluate("not json", json.dumps(SCORES))

    assert record.evaluation.valid_format
    assert record.evaluation.correctness == 9
    assert record.evaluation.length == 4
    assert record.metadata.attempt == 2


def test_evaluation_that_always_fails_is_recorded_without_scores():
    out_of_range = json.dumps(SCORES | {"correctness": 11})

    record = evaluate("not json", out_of_range)

    assert not record.evaluation.valid_format
    assert record.evaluation.correctness is None
    assert "schema validation failed" in record.evaluation.error
