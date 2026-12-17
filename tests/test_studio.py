"""Tests for the prompt helpers of studio.py (no models are loaded)."""

from studio import STYLE_PREFIX, styled_prompt


def test_style_is_added_in_front_of_the_prompt():
    assert styled_prompt("a cafe at night") == f"{STYLE_PREFIX}, a cafe at night"


def test_prompt_that_names_van_gogh_is_kept():
    prompt = "Wheat field in the style of Van Gogh"
    assert styled_prompt(prompt) == prompt
