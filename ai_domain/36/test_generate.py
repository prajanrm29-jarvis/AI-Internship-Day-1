import pytest
from generate import prompt_at
def test_prompt_is_valid():
    assert "ticket" in prompt_at(0).lower()
def test_prompt_repeats():
    assert prompt_at(0) == prompt_at(4)
def test_negative_index():
    with pytest.raises(ValueError):
        prompt_at(-1)
