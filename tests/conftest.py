"""
conftest.py — Shared pytest fixtures for all tests.

Why it exists: fixtures defined here are auto-available to every test
without explicit imports, following pytest conventions.
"""
import pytest
from PIL import Image
from src.data.schema import ScienceQASample, AgentTrace, TraceStep


@pytest.fixture
def sample_with_image():
    img = Image.new("RGB", (224, 224), color=(128, 64, 32))
    return ScienceQASample(
        sample_id=0,
        question="What color is the sky in the image?",
        choices=["Red", "Blue", "Green", "Yellow"],
        answer=1,
        lecture="The sky appears blue due to Rayleigh scattering.",
        solution="The sky is blue because sunlight scatters off nitrogen molecules.",
        subject="natural science",
        topic="physics",
        category="optics",
        skill="image interpretation",
        grade="grade 5",
        has_image=True,
        image=img,
    )


@pytest.fixture
def sample_no_image():
    return ScienceQASample(
        sample_id=1,
        question="What is the chemical formula for water?",
        choices=["H2O", "CO2", "NaCl", "O2"],
        answer=0,
        lecture="Water is a polar molecule.",
        solution="Water consists of two hydrogen atoms bonded to one oxygen atom.",
        subject="natural science",
        topic="chemistry",
        category="molecular biology",
        skill="formula recall",
        grade="grade 3",
        has_image=False,
        image=None,
    )


@pytest.fixture
def minimal_trace(sample_with_image):
    t = AgentTrace(
        sample_id=0,
        question=sample_with_image.question,
        correct_answer=sample_with_image.answer_text,
    )
    t.steps = [TraceStep(step_idx=0, thought="I see blue.", action="", action_input="", observation="")]
    t.final_answer = "B"
    t.is_correct = True
    t.num_steps = 1
    t.tool_calls = 0
    return t
