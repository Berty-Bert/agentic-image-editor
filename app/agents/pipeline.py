"""LangGraph-orchestrated multi-agent pipeline for image editing."""

from __future__ import annotations

import json
import logging
import time
from typing import TypedDict

from langgraph.graph import StateGraph, END
from PIL import Image

from app.agents.vision import run_vision
from app.agents.planner import run_planner
from app.agents.editor import run_editor
from app.agents.critic import run_critic
from app.config import MAX_RETRIES, OUTPUT_DIR
from app.services.hf_models import refine_instruction


logger = logging.getLogger("agentic_image_editor.pipeline")


def _preview(value: str, limit: int = 120) -> str:
    compact = " ".join(value.split())
    if len(compact) <= limit:
        return compact
    return f"{compact[:limit].rstrip()}..."


def _log_phase(job_id: str, phase: str, event: str, **details: object) -> None:
    payload = json.dumps(details, ensure_ascii=False, default=str) if details else "{}"
    logger.info("job=%s phase=%s event=%s details=%s", job_id, phase, event, payload)


class PipelineState(TypedDict):
    job_id: str
    user_prompt: str
    image_path: str
    caption_before: str
    plan: str
    edit_instruction: str
    edited_image_path: str
    caption_after: str
    critic_result: dict
    critique_feedback: str
    retry_count: int
    agent_logs: list[dict]  # [{agent_name, output_text}]
    status: str


# ── Node functions ──────────────────────────────────────────────

def vision_node(state: PipelineState) -> dict:
    start_time = time.perf_counter()
    _log_phase(state["job_id"], "vision", "start", image_path=state["image_path"])
    image = Image.open(state["image_path"]).convert("RGB")
    caption = run_vision(image)
    _log_phase(
        state["job_id"],
        "vision",
        "complete",
        duration_s=round(time.perf_counter() - start_time, 2),
        caption=_preview(caption),
    )
    return {
        "caption_before": caption,
        "agent_logs": state["agent_logs"] + [{"agent_name": "vision", "output_text": caption}],
    }


def planner_node(state: PipelineState) -> dict:
    start_time = time.perf_counter()
    _log_phase(
        state["job_id"],
        "planning",
        "start",
        user_prompt=_preview(state["user_prompt"]),
        caption=_preview(state["caption_before"]),
    )
    plan = run_planner(state["user_prompt"], state["caption_before"])
    _log_phase(
        state["job_id"],
        "planning",
        "complete",
        duration_s=round(time.perf_counter() - start_time, 2),
        instruction=_preview(plan),
    )
    return {
        "plan": plan,
        "edit_instruction": plan,
        "agent_logs": state["agent_logs"] + [{"agent_name": "planner", "output_text": plan}],
    }


def editor_node(state: PipelineState) -> dict:
    start_time = time.perf_counter()
    _log_phase(
        state["job_id"],
        "image_generation",
        "start",
        retry_count=state["retry_count"],
        instruction=_preview(state["edit_instruction"]),
    )
    image = Image.open(state["image_path"]).convert("RGB")
    edited = run_editor(image, state["edit_instruction"])

    out_filename = f"{state['job_id']}_edited_{state['retry_count']}.png"
    out_path = str(OUTPUT_DIR / out_filename)
    edited.save(out_path)

    _log_phase(
        state["job_id"],
        "image_generation",
        "complete",
        retry_count=state["retry_count"],
        duration_s=round(time.perf_counter() - start_time, 2),
        output_path=out_path,
    )

    return {
        "edited_image_path": out_path,
        "agent_logs": state["agent_logs"] + [
            {
                "agent_name": "editor",
                "output_text": json.dumps(
                    {"instruction": state["edit_instruction"], "output_path": out_path},
                    ensure_ascii=False,
                ),
            }
        ],
    }


def critic_node(state: PipelineState) -> dict:
    start_time = time.perf_counter()
    _log_phase(
        state["job_id"],
        "critique",
        "start",
        retry_count=state["retry_count"],
        edited_image_path=state["edited_image_path"],
    )
    # Caption the edited image
    edited_img = Image.open(state["edited_image_path"]).convert("RGB")
    caption_after = run_vision(edited_img)

    result = run_critic(state["user_prompt"], state["edit_instruction"], state["caption_before"], caption_after)
    feedback = result.get("revision_hint") or result.get("reason", "")

    _log_phase(
        state["job_id"],
        "critique",
        "complete",
        retry_count=state["retry_count"],
        duration_s=round(time.perf_counter() - start_time, 2),
        passed=result.get("passed", False),
        score=result.get("score", 0),
        similarity=result.get("caption_similarity", 0.0),
        guardrail_failed=result.get("guardrail_failed", False),
        reason=_preview(result.get("reason", "")),
    )

    return {
        "caption_after": caption_after,
        "critic_result": result,
        "critique_feedback": feedback,
        "agent_logs": state["agent_logs"] + [
            {
                "agent_name": "critic",
                "output_text": json.dumps(
                    {
                        "passed": result.get("passed", False),
                        "score": result.get("score", 0),
                        "guardrail_failed": result.get("guardrail_failed", False),
                        "caption_similarity": result.get("caption_similarity", 0.0),
                        "reason": result.get("reason", ""),
                        "revision_hint": feedback,
                    },
                    ensure_ascii=False,
                ),
            }
        ],
    }


def retry_or_end(state: PipelineState) -> str:
    if state["critic_result"]["passed"]:
        return "done"
    if state["retry_count"] >= MAX_RETRIES:
        return "done"
    return "retry"


def increment_retry(state: PipelineState) -> dict:
    _log_phase(
        state["job_id"],
        "retry",
        "start",
        retry_count=state["retry_count"],
        feedback=_preview(state["critique_feedback"]),
    )
    refined_instruction = refine_instruction(state["user_prompt"], state["edit_instruction"], state["critique_feedback"])
    _log_phase(
        state["job_id"],
        "retry",
        "complete",
        retry_count=state["retry_count"] + 1,
        refined_instruction=_preview(refined_instruction),
    )
    return {
        "retry_count": state["retry_count"] + 1,
        "edit_instruction": refined_instruction,
        "agent_logs": state["agent_logs"]
        + [{"agent_name": "refiner", "output_text": refined_instruction}],
    }


# ── Build Graph ─────────────────────────────────────────────────

def build_pipeline() -> StateGraph:
    graph = StateGraph(PipelineState)

    graph.add_node("vision", vision_node)
    graph.add_node("planner", planner_node)
    graph.add_node("editor", editor_node)
    graph.add_node("critic", critic_node)
    graph.add_node("increment_retry", increment_retry)

    graph.set_entry_point("vision")
    graph.add_edge("vision", "planner")
    graph.add_edge("planner", "editor")
    graph.add_edge("editor", "critic")

    graph.add_conditional_edges(
        "critic",
        retry_or_end,
        {"done": END, "retry": "increment_retry"},
    )
    graph.add_edge("increment_retry", "editor")

    return graph.compile()


# compiled singleton
_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = build_pipeline()
    return _pipeline


def run_pipeline(job_id: str, user_prompt: str, image_path: str) -> PipelineState:
    pipe = get_pipeline()
    _log_phase(job_id, "pipeline", "start", image_path=image_path, user_prompt=_preview(user_prompt))
    initial_state: PipelineState = {
        "job_id": job_id,
        "user_prompt": user_prompt,
        "image_path": image_path,
        "caption_before": "",
        "plan": "",
        "edit_instruction": "",
        "edited_image_path": "",
        "caption_after": "",
        "critic_result": {},
        "critique_feedback": "",
        "retry_count": 0,
        "agent_logs": [],
        "status": "processing",
    }
    result = pipe.invoke(initial_state)
    result["status"] = "completed" if result["critic_result"].get("passed") else "completed_with_issues"
    _log_phase(
        job_id,
        "pipeline",
        "complete",
        status=result.get("status"),
        passed=result.get("critic_result", {}).get("passed", False),
        retries=result.get("retry_count", 0),
    )
    return result
