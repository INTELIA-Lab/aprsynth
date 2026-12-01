import pytest

from aprsynth.models import ModelOutput, ValidationOptions
from aprsynth.validators import validate_model_output


def is_change(buggy_code, fixed_code):
    output = ModelOutput(buggy_code=buggy_code, fixed_code=fixed_code)
    return validate_model_output(output, ValidationOptions(min_code_lines=0)).valid


@pytest.mark.parametrize(
    "buggy_code, fixed_code",
    [
        ("for x in xs:\n    f(x)\n    return x\n", "for x in xs:\n    f(x)\nreturn x\n"),
        ('name = "ab"\n', 'name = "a b"\n'),
    ],
)
def test_indentation_and_string_changes_are_accepted(buggy_code, fixed_code):
    assert is_change(buggy_code, fixed_code)


def test_blank_lines_and_trailing_spaces_are_rejected():
    assert not is_change("a = 1\nb = 2\n", "a = 1   \r\n\r\nb = 2")
