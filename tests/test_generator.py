import pytest

from aprsynth.generator import (
    GenerationJob,
    generate_one,
    parse_tagged_generation_output,
)
from aprsynth.models import GeneratedSample, GenerationConfig, InvalidSample

CONFIG = GenerationConfig(
    models=[{"name": "generator"}],
    validation={"min_code_lines": 0, "max_retries": 2},
)
JOB = GenerationJob(index=0, language="Python", bug="off-by-one")
VALID_OUTPUT = """<error_description>wrong bound</error_description>
<buggy_code>
```python
range(n + 1)
```
</buggy_code>
<fixed_code>range(n)</fixed_code>"""


class FakeClient:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.seeds = []

    def chat(self, messages, **options):
        self.seeds.append(options["seed"])
        return self.responses.pop(0)


def test_parsing_extracts_the_tags_and_strips_code_fences():
    output = parse_tagged_generation_output("preamble " + VALID_OUTPUT)

    assert output.error_description == "wrong bound"
    assert output.buggy_code == "range(n + 1)"
    assert output.fixed_code == "range(n)"


def test_parsing_rejects_output_without_the_tags():
    with pytest.raises(ValueError):
        parse_tagged_generation_output("range(n)")


def test_invalid_output_is_retried_with_a_new_seed():
    client = FakeClient("no tags", VALID_OUTPUT)

    result = generate_one(JOB, CONFIG, client, "run")

    assert isinstance(result, GeneratedSample)
    assert result.metadata.attempt == 2
    assert len(set(client.seeds)) == 2


def test_request_that_always_fails_is_kept_as_invalid():
    client = FakeClient("first", "second", "third")

    result = generate_one(JOB, CONFIG, client, "run")

    assert isinstance(result, InvalidSample)
    assert result.raw_output == "third"
    assert result.validation.errors
