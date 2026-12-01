import json

import yaml

from aprsynth.cli import main
from aprsynth.client import OpenAICompatibleClient

BUGGY_CODE = "def total(xs):\n    result = 0\n    for x in xs[1:]:\n        result += x\n    return result"
FIXED_CODE = BUGGY_CODE.replace("xs[1:]", "xs")
GENERATION = f"""<error_description>skips the first value</error_description>
<buggy_code>{BUGGY_CODE}</buggy_code>
<fixed_code>{FIXED_CODE}</fixed_code>"""
SCORES = {
    "correctness": 10,
    "code_quality": 10,
    "security": 10,
    "performance": 10,
    "completeness": 10,
}


def fake_chat(client, messages, **options):
    if client.config.name == "evaluator":
        return json.dumps(SCORES)
    return GENERATION


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_pipeline_runs_the_three_stages(tmp_path, monkeypatch):
    monkeypatch.setattr(OpenAICompatibleClient, "check_ready", lambda client: True)
    monkeypatch.setattr(OpenAICompatibleClient, "chat", fake_chat)
    run_dir = tmp_path / "run"
    config = {
        "output_dir": str(run_dir),
        "models": [{"name": "generator"}],
        "evaluators": [{"name": "evaluator"}],
        "generation": {"num_examples": 3, "bugs": ["off-by-one"]},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))

    assert main(["pipeline", "--config", str(config_path)]) == 0

    assert len(read_rows(run_dir / "samples.jsonl")) == 3
    assert len(read_rows(run_dir / "evaluations.jsonl")) == 3
    # the three samples share the bug and the code, so only one is kept
    selected = read_rows(run_dir / "selected_samples.jsonl")
    assert [row["final_score"] for row in selected] == [10.0]
