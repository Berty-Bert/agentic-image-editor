"""Planner agent: converts user prompt + image caption into structured edit instructions."""

from app.services.hf_models import generate_plan


def run_planner(user_prompt: str, caption: str) -> str:
    return generate_plan(user_prompt, caption)
