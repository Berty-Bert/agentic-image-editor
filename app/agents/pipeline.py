"""LangGraph-orchestrated multi-agent pipeline for image editing."""

from __future__ import annotations

import json
from typing import TypedDict

from langgraph.graph import StateGraph, END
from PIL import Image

from app.agents.vision import run_vision
from app.agents.planner import run_planner
from app.agents.editor import run_editor
from app.agents.critic import run_critic
from app.config import MAX_RETRIES, OUTPUT_DIR
from app.services.hf_models import refine_instruction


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
    image = Image.open(state["image_path"]).convert("RGB")
    caption = run_vision(image)
    return {
        "caption_before": caption,
        "agent_logs": state["agent_logs"] + [{"agent_name": "vision", "output_text": caption}],
    }


def planner_node(state: PipelineState) -> dict:
    plan = run_planner(state["user_prompt"], state["caption_before"])
    return {
        "plan": plan,
        "edit_instruction": plan,
        "agent_logs": state["agent_logs"] + [{"agent_name": "planner", "output_text": plan}],
    }


def editor_node(state: PipelineState) -> dict:
    image = Image.open(state["image_path"]).convert("RGB")
    edited = run_editor(image, state["edit_instruction"])

    out_filename = f"{state['job_id']}_edited_{state['retry_count']}.png"
    out_path = str(OUTPUT_DIR / out_filename)
    edited.save(out_path)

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
    # Caption the edited image
    edited_img = Image.open(state["edited_image_path"]).convert("RGB")
    caption_after = run_vision(edited_img)

    result = run_critic(state["user_prompt"], state["edit_instruction"], state["caption_before"], caption_after)
    feedback = result.get("revision_hint") or result.get("reason", "")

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
    refined_instruction = refine_instruction(state["user_prompt"], state["edit_instruction"], state["critique_feedback"])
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
    return result
