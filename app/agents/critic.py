"""Critic agent: evaluates whether the edit matches user intent."""

from app.services.hf_models import critique_result


def run_critic(user_prompt: str, edit_instruction: str, caption_before: str, caption_after: str) -> dict:
    return critique_result(user_prompt, edit_instruction, caption_before, caption_after)
