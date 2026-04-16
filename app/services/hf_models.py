"""Lazy-loaded HuggingFace model wrappers."""

import re
from difflib import SequenceMatcher

from PIL import Image

from app.config import CAPTION_MODEL, EDIT_MODEL, LLM_MODEL

# Singletons — loaded on first use
_caption_pipeline = None
_edit_pipeline = None
_llm_pipeline = None


def get_caption_pipeline():
    global _caption_pipeline
    if _caption_pipeline is None:
        from transformers import pipeline
        _caption_pipeline = pipeline(
            "image-to-text",
            model=CAPTION_MODEL,
            max_new_tokens=50,
        )
    return _caption_pipeline


def get_llm_pipeline():
    global _llm_pipeline
    if _llm_pipeline is None:
        from transformers import pipeline
        _llm_pipeline = pipeline(
            "text2text-generation",
            model=LLM_MODEL,
            max_new_tokens=128,
        )
    return _llm_pipeline


def get_edit_pipeline():
    global _edit_pipeline
    if _edit_pipeline is None:
        import torch
        from diffusers import StableDiffusionInstructPix2PixPipeline
        _edit_pipeline = StableDiffusionInstructPix2PixPipeline.from_pretrained(
            EDIT_MODEL,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            safety_checker=None,
        )
        if torch.cuda.is_available():
            _edit_pipeline = _edit_pipeline.to("cuda")
    return _edit_pipeline


def _normalize_text(value: str) -> str:
    tokens = re.findall(r"[a-z0-9]+", value.lower())
    return " ".join(tokens)


def _caption_similarity(before: str, after: str) -> float:
    before_norm = _normalize_text(before)
    after_norm = _normalize_text(after)
    if not before_norm or not after_norm:
        return 0.0
    return SequenceMatcher(None, before_norm, after_norm).ratio()


def _parse_critique_output(text: str) -> dict:
    parsed = {
        "passed": False,
        "score": 0,
        "reason": text.strip(),
        "revision_hint": "Tighten the edit so the visible change matches the request.",
        "caption_similarity": 0.0,
        "guardrail_failed": False,
    }

    for line in (line.strip() for line in text.splitlines() if line.strip()):
        lower = line.lower()
        if lower.startswith("verdict:"):
            verdict = line.split(":", 1)[1].strip().upper()
            parsed["passed"] = verdict.startswith("PASS")
        elif lower.startswith("score:"):
            match = re.search(r"(\d+)", line)
            if match:
                parsed["score"] = max(0, min(100, int(match.group(1))))
        elif lower.startswith("reason:"):
            parsed["reason"] = line.split(":", 1)[1].strip()
        elif lower.startswith("revision_hint:"):
            parsed["revision_hint"] = line.split(":", 1)[1].strip()

    return parsed


def caption_image(image: Image.Image) -> str:
    pipe = get_caption_pipeline()
    result = pipe(image)
    return result[0]["generated_text"]


def generate_plan(user_prompt: str, caption: str) -> str:
    pipe = get_llm_pipeline()
    prompt = (
        f"You are an image editing planner. Given a user request and image description, "
        f"produce a concise editing instruction.\n"
        f"Image description: {caption}\n"
        f"User request: {user_prompt}\n"
        f"Editing instruction:"
    )
    result = pipe(prompt)
    return result[0]["generated_text"]


def critique_result(
    user_prompt: str,
    edit_instruction: str,
    caption_before: str,
    caption_after: str,
) -> dict:
    pipe = get_llm_pipeline()
    similarity = _caption_similarity(caption_before, caption_after)
    # Only fire the guardrail on truly identical captions — BLIP captions for
    # legitimately edited images still score 0.92–0.98, so a lower threshold
    # would always force-fail even successful edits.
    guardrail_failed = not caption_after.strip() or caption_before.strip() == caption_after.strip()

    prompt = (
        "You are a strict image-edit critic. Decide whether the edit satisfies the request.\n"
        "Use the planned instruction and the before/after captions.\n"
        "Fail if the edited caption is effectively unchanged or if the requested change is not visible.\n\n"
        "Return exactly these four lines:\n"
        "verdict: PASS or FAIL\n"
        "score: 0-100\n"
        "reason: one short sentence\n"
        "revision_hint: one short sentence for improving the edit\n\n"
        f"User request: {user_prompt}\n"
        f"Planned edit: {edit_instruction}\n"
        f"Before caption: {caption_before}\n"
        f"After caption: {caption_after}\n"
    )
    result = pipe(prompt)
    text = result[0]["generated_text"].strip()
    parsed = _parse_critique_output(text)
    parsed["caption_similarity"] = round(similarity, 3)
    parsed["guardrail_failed"] = guardrail_failed

    if guardrail_failed:
        parsed["passed"] = False
        guardrail_reason = "The edited caption is too similar to the original caption."
        if not caption_after.strip():
            guardrail_reason = "The edited caption is empty."
        parsed["reason"] = f"{guardrail_reason} {parsed['reason']}".strip()
        parsed["revision_hint"] = f"{parsed['revision_hint']} Make a more visible change.".strip()

    if parsed["score"] == 0:
        parsed["score"] = 100 if parsed["passed"] else 40

    return parsed


def refine_instruction(user_prompt: str, current_instruction: str, critique_feedback: str) -> str:
    pipe = get_llm_pipeline()
    prompt = (
        "You are revising an image editing instruction after critique.\n"
        "Return one concise edit instruction only.\n\n"
        f"User request: {user_prompt}\n"
        f"Current instruction: {current_instruction}\n"
        f"Critique feedback: {critique_feedback}\n"
        "Revised instruction:"
    )
    result = pipe(prompt)
    text = result[0]["generated_text"].strip()
    return text or current_instruction


def edit_image(image: Image.Image, instruction: str) -> Image.Image:
    pipe = get_edit_pipeline()
    result = pipe(
        instruction,
        image=image,
        num_inference_steps=20,
        image_guidance_scale=1.5,
        guidance_scale=7.0,
    ).images[0]
    return result
