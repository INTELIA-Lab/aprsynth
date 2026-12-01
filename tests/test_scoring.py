from aprsynth.models import EvaluationRecord
from aprsynth.scoring import score_samples


def sample(sample_id):
    return {
        "sample_id": sample_id,
        "generated_output": {"buggy_code": sample_id, "fixed_code": sample_id},
        "metadata": {"bug": "bug", "language": "Python"},
        "resolved_description": "description",
    }


def record(sample_id, length, score):
    evaluation = {"length": length, "valid_format": score is not None}
    if score is not None:
        for name in ("correctness", "code_quality", "security", "performance", "completeness"):
            evaluation[name] = score
    return EvaluationRecord(
        sample_id=sample_id,
        run_id="run",
        generated_by="generator",
        evaluator_model="evaluator",
        self_evaluation=False,
        prompt_version="version",
        source_path="samples.jsonl",
        error_description="description",
        diff="",
        evaluation=evaluation,
        metadata={"attempt": 1, "created_at": "now"},
    )


def test_failed_evaluation_does_not_change_other_scores():
    scored = score_samples(
        samples={"short": sample("short"), "long": sample("long")},
        records=[record("short", 20, 9), record("long", 200, None)],
        threshold=8.5,
        weight_config="balanced",
    )
    scores = {item.sample_id: item.final_score for item in scored}
    assert scores["short"] == 9.2
