"""
SpotLight — Gradio UI
Connects the LangGraph pipeline to the web interface.
"""
from __future__ import annotations
import os
import shutil
import cv2
import numpy as np
import gradio as gr
import nest_asyncio
nest_asyncio.apply()

from config import INPUT_VIDEO
from agents.graph import run_pipeline
from core.functions import (
    draw_quad_on_frame, draw_box_on_frame,
    quad_to_bbox, quad_to_corners_array,
)

# ── Shared UI State ───────────────────────────────────────────────
ui_state = {
    "best_path":    None,
    "surface_type": None,
    "qwen_quad":    None,
    "manual_quad":  None,
    "video_path":   None,
    "ad_path":      None,
    "orig_w":       0,
    "orig_h":       0,
}


# ── Step 1: Analyze ───────────────────────────────────────────────
def step1_analyze(video_file, ad_file, user_prompt):
    if video_file is None or ad_file is None or not user_prompt:
        return None, None, "⚠️ Upload both files and enter a prompt."

    ad_ext   = os.path.splitext(ad_file)[1].lower()
    ad_path  = f"/kaggle/working/input_ad{ad_ext}"
    shutil.copy(video_file, INPUT_VIDEO)
    shutil.copy(ad_file, ad_path)

    ui_state["video_path"] = INPUT_VIDEO
    ui_state["ad_path"]    = ad_path

    # Run partial pipeline (env → qwen → detect only)
    from agents.graph import build_graph
    from langgraph.graph import END

    app          = build_graph()
    partial_state = app.invoke({
        "video_path":  INPUT_VIDEO,
        "ad_path":     ad_path,
        "user_prompt": user_prompt,
    })

    ui_state["best_path"]    = partial_state.get("best_path")
    ui_state["surface_type"] = partial_state.get("surface_type")
    ui_state["qwen_quad"]    = partial_state.get("quad")
    ui_state["orig_w"]       = partial_state.get("orig_w", 0)
    ui_state["orig_h"]       = partial_state.get("orig_h", 0)

    # Store full partial state for later
    ui_state["_partial"] = partial_state

    quad    = ui_state["qwen_quad"]
    surface = ui_state["surface_type"]
    best    = ui_state["best_path"]

    if surface in ("wall", "billboard", "other"):
        preview = draw_quad_on_frame(best, quad)
    else:
        preview = draw_box_on_frame(best, quad_to_bbox(quad))

    reason = partial_state.get("detection_reason", "")
    qr     = partial_state.get("qwen_result", {})
    info   = (
        f"Frame #{partial_state.get('best_idx', 0)} · Surface: {surface}<br>"
        f"<em>{qr.get('frame_reason', '')}</em><br><br>"
        f"<strong>Detection:</strong> <em>{reason}</em>"
    )
    return preview, gr.update(value=best), f'<div class="info-box">{info}</div>'


# ── Step 2a: Accept AI Quad ───────────────────────────────────────
def step2_accept():
    quad    = ui_state["qwen_quad"]
    surface = ui_state["surface_type"]
    best    = ui_state["best_path"]
    if quad is None or best is None:
        return None, "⚠️ Analyze first."
    ui_state["manual_quad"] = None  # use AI quad
    if surface in ("wall", "billboard", "other"):
        preview = draw_quad_on_frame(best, quad, color=(0, 200, 255))
    else:
        preview = draw_box_on_frame(best, quad_to_bbox(quad), color=(0, 200, 255))
    return preview, "✅ AI placement accepted — ready to generate!"


# ── Step 2b: Manual Box ───────────────────────────────────────────
def step2_manual(edited):
    if edited is None:
        return None, ""
    layers = edited.get("layers", [])
    if not layers:
        return None, ""
    layer = np.array(layers[0])
    if layer.ndim < 3 or layer.shape[2] < 4:
        return None, ""
    alpha = layer[:, :, 3]
    ys, xs = np.where(alpha > 10)
    if len(xs) < 30:
        return None, "⚠️ Draw a larger region."

    points   = np.column_stack((xs, ys)).astype(np.float32)
    lh, lw   = layer.shape[:2]
    sx, sy   = ui_state["orig_w"] / lw, ui_state["orig_h"] / lh
    hull     = cv2.convexHull(points)
    epsilon  = 0.02 * cv2.arcLength(hull, True)
    approx   = cv2.approxPolyDP(hull, epsilon, True)
    pts      = approx.reshape(-1, 2) if len(approx) >= 4 else \
               cv2.boxPoints(cv2.minAreaRect(points))
    if len(pts) > 4:
        pts = cv2.boxPoints(cv2.minAreaRect(pts.astype(np.float32)))
    pts      = np.array([[int(x * sx), int(y * sy)] for x, y in pts])
    s        = pts.sum(axis=1)
    diff     = np.diff(pts, axis=1).ravel()
    quad     = {
        "tl": pts[np.argmin(s)].tolist(),
        "br": pts[np.argmax(s)].tolist(),
        "tr": pts[np.argmin(diff)].tolist(),
        "bl": pts[np.argmax(diff)].tolist(),
    }
    ui_state["manual_quad"] = quad
    preview = draw_quad_on_frame(ui_state["best_path"], quad, color=(0, 255, 120))
    w = int(np.linalg.norm(np.array(quad["tr"]) - np.array(quad["tl"])))
    h = int(np.linalg.norm(np.array(quad["bl"]) - np.array(quad["tl"])))
    return preview, f"✅ Manual quad: w={w}px h={h}px"


# ── Step 3: Generate ──────────────────────────────────────────────
def step3_generate():
    partial = ui_state.get("_partial")
    if partial is None:
        return None

    manual_quad = ui_state.get("manual_quad")
    if manual_quad:
        partial["quad"]         = manual_quad
        partial["coords"]       = quad_to_bbox(manual_quad)
        partial["manual_quad"]  = manual_quad

    # Resume pipeline from inpaint_frame onward
    from agents.nodes import (
        node_inpaint_frame, node_track_and_propagate,
        node_composite_frames, node_encode_video,
    )
    state = partial
    state = node_inpaint_frame(state)
    state = node_track_and_propagate(state)
    state = node_composite_frames(state)
    state = node_encode_video(state)
    return state.get("output_path")


# ── Reset ─────────────────────────────────────────────────────────
def reset_all():
    for k in ui_state:
        ui_state[k] = None if k not in ("orig_w", "orig_h") else 0
    return None, None, "", None, "", None, None, ""


# ── CSS ───────────────────────────────────────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');
:root {
  --bg:#080a0f; --surface:#0f1318; --surface2:#161b23;
  --border:rgba(255,255,255,0.06); --accent:#00e5a0; --accent2:#0066ff;
  --text:#e8eaf0; --muted:rgba(232,234,240,0.45); --radius:12px;
}
body, .gradio-container { background:var(--bg)!important; font-family:'DM Sans',sans-serif!important; color:var(--text)!important; }
.spotlight-header { text-align:center; padding:56px 24px 40px; }
.spotlight-logo { font-family:'Syne',sans-serif; font-size:52px; font-weight:800; letter-spacing:-2px; color:var(--text); margin:0; }
.spotlight-logo span { color:var(--accent); }
.spotlight-tagline { font-size:15px; color:var(--muted); margin:10px 0 0; }
.step-label { font-family:'Syne',sans-serif; font-size:11px; font-weight:700; letter-spacing:3px; text-transform:uppercase; color:var(--accent); margin-bottom:6px; }
.step-title { font-family:'Syne',sans-serif; font-size:20px; font-weight:700; color:var(--text); margin-bottom:20px; }
.panel { background:var(--surface); border:1px solid var(--border); border-radius:var(--radius); padding:28px; margin-bottom:16px; }
.btn-primary { background:var(--accent)!important; color:#000!important; font-family:'Syne',sans-serif!important; font-weight:700!important; border:none!important; border-radius:8px!important; padding:12px 28px!important; }
.btn-accept  { background:var(--accent)!important; color:#000!important; font-family:'Syne',sans-serif!important; font-weight:700!important; border:none!important; border-radius:8px!important; padding:12px 28px!important; width:100%!important; }
.btn-manual  { background:var(--surface2)!important; color:var(--text)!important; border:1px solid var(--border)!important; border-radius:8px!important; padding:12px 28px!important; width:100%!important; }
.btn-generate { background:linear-gradient(135deg,var(--accent2),#0044cc)!important; color:#fff!important; font-family:'Syne',sans-serif!important; font-weight:800!important; font-size:16px!important; border:none!important; border-radius:10px!important; padding:16px 40px!important; width:100%!important; }
.btn-reset   { background:transparent!important; color:rgba(255,80,80,0.8)!important; border:1px solid rgba(255,80,80,0.3)!important; border-radius:8px!important; padding:10px 22px!important; }
.info-box    { background:rgba(0,229,160,0.06); border:1px solid rgba(0,229,160,0.15); border-radius:8px; padding:12px 16px; font-size:13px; color:rgba(0,229,160,0.9); margin-top:12px; line-height:1.6; }
"""


# ── Build UI ──────────────────────────────────────────────────────
def build_ui():
    with gr.Blocks(css=CSS, title="SpotLight — AI Ad Insertion") as demo:

        gr.HTML("""
        <div class="spotlight-header">
          <h1 class="spotlight-logo">Spot<span>Light</span></h1>
          <p class="spotlight-tagline">AI-powered advertisement insertion · seamlessly integrated into any scene</p>
        </div>
        """)

        # Step 1
        gr.HTML('<div class="panel"><div class="step-label">Step 01</div>'
                '<div class="step-title">Upload &amp; Analyze Scene</div>')
        with gr.Row():
            with gr.Column(scale=1):
                video_input  = gr.File(label="Scene Video", file_types=[".mp4", ".avi", ".mov"])
                ad_input     = gr.File(label="Ad — Image or Video",
                                       file_types=[".png", ".jpg", ".jpeg", ".mp4", ".avi", ".mov"])
                prompt_input = gr.Textbox(label="Placement Prompt",
                                          placeholder="e.g. Place the ad on the stone wall to the right",
                                          lines=2)
                analyze_btn  = gr.Button("Analyze Scene →", elem_classes=["btn-primary"])
            with gr.Column(scale=2):
                suggestion_out = gr.Image(label="AI Suggested Placement")
                info_out       = gr.HTML(value='')
        gr.HTML("</div><hr style='border-color:rgba(255,255,255,0.06);margin:32px 0;'>")

        # Step 2
        gr.HTML('<div class="panel"><div class="step-label">Step 02</div>'
                '<div class="step-title">Confirm or Adjust Placement</div>')
        with gr.Row():
            with gr.Column(scale=1):
                accept_btn  = gr.Button("✓ Accept AI Placement", elem_classes=["btn-accept"])
                box_status  = gr.HTML(value="")
                confirm_btn = gr.Button("✓ Use Manual Box", elem_classes=["btn-manual"])
            with gr.Column(scale=2):
                editor      = gr.ImageEditor(label="Draw placement area (Option B)",
                                             height=480, transforms=[], eraser=False,
                                             brush=gr.Brush(default_color="#00e5a0", default_size=3))
                box_preview = gr.Image(label="Confirmed Placement")
        gr.HTML("</div><hr style='border-color:rgba(255,255,255,0.06);margin:32px 0;'>")

        # Step 3
        gr.HTML('<div class="panel"><div class="step-label">Step 03</div>'
                '<div class="step-title">Generate Final Video</div>')
        with gr.Row():
            with gr.Column(scale=1):
                generate_btn = gr.Button("Generate Video ↗", elem_classes=["btn-generate"])
                reset_btn    = gr.Button("↺ Reset &amp; Start Over", elem_classes=["btn-reset"])
            with gr.Column(scale=2):
                video_out = gr.Video(label="Final Video")
        gr.HTML("</div>")

        # Wiring
        def analyze_wrap(video_file, ad_file, prompt):
            preview, raw_frame, info = step1_analyze(video_file, ad_file, prompt)
            return preview, info, raw_frame

        analyze_btn.click(analyze_wrap, [video_input, ad_input, prompt_input],
                          [suggestion_out, info_out, editor])
        accept_btn.click(step2_accept,   [], [box_preview, box_status])
        confirm_btn.click(step2_manual, [editor], [box_preview, box_status])
        generate_btn.click(step3_generate, [], [video_out])
        reset_btn.click(reset_all, [],
                        [video_input, ad_input, prompt_input,
                         suggestion_out, info_out, editor, box_preview, box_status])

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(share=True)
