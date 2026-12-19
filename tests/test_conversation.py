import pytest
from pydantic import ValidationError

from pdf_qa.conversation import resolve
from pdf_qa.domain import Question


def test_follow_up_keeps_latest_topic():
    history = ["What is Equation 1?", "can you explain the figure 2?", "Why?"]
    resolved = resolve("exaplin in depth", history)
    assert "figure 2" in resolved and "explain in depth" in resolved
    assert "Equation 1" not in resolved
    assert "figure 2" in resolve("How does it work?", history)
    for question in ["Explain Figure 6", "How is the model trained?"]:
        assert resolve(question, history) == question


def test_history_is_optional_and_bounded():
    assert Question(text="test").history == []
    with pytest.raises(ValidationError):
        Question(text="test", history=["a"] * 5)
