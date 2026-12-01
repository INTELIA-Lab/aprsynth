from aprsynth.models import EvaluationRecord
from aprsynth.scoring import score_samples


def sample(sample_id):
    return {
        "sample_id": sample_id,
        "generated_output": {"buggy_code": sample_id, "fixed_code": sample_id},
        "metadata": {"bug": "bug", "language": "Python"},
        "resolved_description": "description",
    }


def record(sample_id, length, score, evaluator="evaluator"):
    evaluation = {"length": length, "valid_format": score is not None}
    if score is not None:
        for name in ("correctness", "code_quality", "security", "performance", "completeness"):
            evaluation[name] = score
    return EvaluationRecord(
        sample_id=sample_id,
        run_id="run",
        generated_by="generator",
        evaluator_model=evaluator,
        self_evaluation=False,
        prompt_version="version",
        source_path="samples.jsonl",
        error_description="description",
        diff="",
        evaluation=evaluation,
        metadata={"attempt": 1, "created_at": "now"},
    )


def score(samples, records):
    scored = score_samples(
        samples=samples,
        records=records,
        threshold=8.5,
        weight_config="balanced",
    )
    return {item.sample_id: item.final_score for item in scored}


def test_score_is_the_weighted_mean_over_valid_evaluations():
    records = [
        record("a", 20, 10, "first"),
        record("a", 20, 5, "second"),
        record("a", 20, None, "third"),
    ]

    # the length score is 10, so the two valid evaluations give 10 and 6
    assert score({"a": sample("a")}, records) == {"a": 8.0}


def test_identical_pairs_are_kept_only_once():
    samples = {"a": sample("a"), "copy": sample("a") | {"sample_id": "copy"}}

    scores = score(samples, [record("a", 20, 9), record("copy", 20, 9)])

    assert len(scores) == 1


def test_failed_evaluation_does_not_change_other_scores():
    samples = {"short": sample("short"), "long": sample("long")}
    records = [record("short", 20, 9), record("long", 200, None)]

    assert score(samples, records)["short"] == 9.2
