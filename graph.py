"""
SpotLight — LangGraph Workflow
Defines the agent graph and state schema.
"""
from __future__ import annotations
from typing import TypedDict, Any
from langgraph.graph import StateGraph, END

from agents.nodes import (
    node_env_check,
    node_extract_frames,
    node_qwen_analyze,
    node_detect_surface,
    node_inpaint_frame,
    node_track_and_propagate,
    node_composite_frames,
    node_encode_video,
)


# ── State Schema ──────────────────────────────────────────────────
class SpotlightState(TypedDict, total=False):
    # Inputs
    video_path:   str
    ad_path:      str
    user_prompt:  str
    # Environment
    env_ok:       bool
    error:        str | None
    # Frame data
    frame_paths:  list[str]
    fps:          float
    orig_w:       int
    orig_h:       int
    # Analysis
    best_path:    str
    best_idx:     int
    surface_type: str
    qwen_result:  dict
    # Detection
    quad:         dict | None
    coords:       dict
    detection_reason: str
    # Manual override
    manual_quad:  dict | None
    # Inpainting
    inpainted_frame: Any   # PIL Image
    inpainted_cv:    Any   # np.ndarray
    # Tracking
    all_fg_masks:        dict
    all_billboard_masks: dict
    keyframe_dets:       dict
    # Compositing
    composited_frames:  dict
    ad_start:           int
    ad_total:           int
    # Output
    output_path: str


# ── Routing ───────────────────────────────────────────────────────
def route_after_env(state: SpotlightState) -> str:
    if state.get("error"):
        return END
    return "extract_frames"


def route_after_detection(state: SpotlightState) -> str:
    """Use manual quad if user provided one, else use AI detection."""
    if state.get("manual_quad"):
        from agents.nodes import quad_to_bbox
        state["quad"]   = state["manual_quad"]
        state["coords"] = quad_to_bbox(state["manual_quad"])
    return "inpaint_frame"


# ── Build Graph ───────────────────────────────────────────────────
def build_graph() -> StateGraph:
    graph = StateGraph(SpotlightState)

    # Register nodes
    graph.add_node("env_check",            node_env_check)
    graph.add_node("extract_frames",       node_extract_frames)
    graph.add_node("qwen_analyze",         node_qwen_analyze)
    graph.add_node("detect_surface",       node_detect_surface)
    graph.add_node("inpaint_frame",        node_inpaint_frame)
    graph.add_node("track_and_propagate",  node_track_and_propagate)
    graph.add_node("composite_frames",     node_composite_frames)
    graph.add_node("encode_video",         node_encode_video)

    # Entry point
    graph.set_entry_point("env_check")

    # Edges
    graph.add_conditional_edges("env_check", route_after_env, {
        "extract_frames": "extract_frames",
        END: END,
    })
    graph.add_edge("extract_frames",      "qwen_analyze")
    graph.add_edge("qwen_analyze",        "detect_surface")
    graph.add_conditional_edges("detect_surface", route_after_detection, {
        "inpaint_frame": "inpaint_frame",
    })
    graph.add_edge("inpaint_frame",       "track_and_propagate")
    graph.add_edge("track_and_propagate", "composite_frames")
    graph.add_edge("composite_frames",    "encode_video")
    graph.add_edge("encode_video",        END)

    return graph.compile()


# ── Convenience Runner ────────────────────────────────────────────
def run_pipeline(video_path: str, ad_path: str, user_prompt: str,
                 manual_quad: dict | None = None) -> dict:
    """
    Run the full SpotLight pipeline.

    Args:
        video_path:   Path to input video
        ad_path:      Path to ad image or video
        user_prompt:  User placement instruction
        manual_quad:  Optional user-drawn quad override

    Returns:
        Final state dict with output_path
    """
    app = build_graph()
    initial_state: SpotlightState = {
        "video_path":  video_path,
        "ad_path":     ad_path,
        "user_prompt": user_prompt,
        "manual_quad": manual_quad,
    }
    final_state = app.invoke(initial_state)
    return final_state
