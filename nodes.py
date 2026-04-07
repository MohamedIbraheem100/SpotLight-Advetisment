"""
SpotLight — LangGraph Agent Nodes
Each node = one step in the pipeline graph.
"""
from __future__ import annotations
import os
import re
import gc
import json
import subprocess
import shutil
import cv2
import numpy as np
import torch
from PIL import Image
from qwen_vl_utils import process_vision_info

from config import (
    SURFACE_CONFIG, SURFACE_TO_QUERY, FOREGROUND_PROMPTS,
    OWL_THRESHOLD, OWL_EVERY_N_FRAMES,
    FRAMES_DIR, FINAL_FRAMES_DIR, SAM2_FRAMES_DIR,
    OUTPUT_VIDEO, INPUT_VIDEO, AD_FIRST_FRAME,
)
from core.models import registry
from core.functions import (
    quad_to_bbox, quad_to_corners_array, get_corners_from_mask,
    dets_to_mask_simple, draw_circular_popup_hq, match_lighting,
    blend_ad_with_wall, load_ad_frames, remove_background,
)
from core.inpainting import run_inpainting


# ══════════════════════════════════════════════════════════════════
# NODE 1 — Environment Check
# ══════════════════════════════════════════════════════════════════
def node_env_check(state: dict) -> dict:
    """Validate GPU + internet before starting."""
    import subprocess

    def run(cmd):
        return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()

    gpu_info = run("nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader")
    if not gpu_info:
        return {**state, "error": "No GPU detected"}

    net = run("curl -s --max-time 5 -o /dev/null -w '%{http_code}' https://huggingface.co")
    if net != "200":
        return {**state, "error": "No internet access"}

    return {**state, "env_ok": True, "error": None}


# ══════════════════════════════════════════════════════════════════
# NODE 2 — Extract Frames
# ══════════════════════════════════════════════════════════════════
def node_extract_frames(state: dict) -> dict:
    """Extract all frames from input video."""
    video_path = state["video_path"]
    shutil.rmtree(FRAMES_DIR, ignore_errors=True)
    shutil.rmtree(FINAL_FRAMES_DIR, ignore_errors=True)
    os.makedirs(FRAMES_DIR, exist_ok=True)
    os.makedirs(FINAL_FRAMES_DIR, exist_ok=True)

    cap         = cv2.VideoCapture(video_path)
    fps         = cap.get(cv2.CAP_PROP_FPS)
    width       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_paths = []
    idx         = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        path = f"{FRAMES_DIR}/frame_{idx:06d}.png"
        cv2.imwrite(path, frame)
        frame_paths.append(path)
        idx += 1
    cap.release()

    print(f"✅ Extracted {len(frame_paths)} frames at {fps:.1f}fps")
    return {**state, "frame_paths": frame_paths, "fps": fps,
            "orig_w": width, "orig_h": height}


# ══════════════════════════════════════════════════════════════════
# NODE 3 — Qwen Scene Analysis
# ══════════════════════════════════════════════════════════════════
def node_qwen_analyze(state: dict) -> dict:
    """Qwen VL analyzes scene and picks best frame + surface type."""
    torch.cuda.set_device(0)
    qwen_model, qwen_processor = registry.qwen

    frame_paths    = state["frame_paths"]
    fps            = state["fps"]
    width, height  = state["orig_w"], state["orig_h"]
    user_prompt    = state["user_prompt"]

    sample_interval = max(1, int(fps * 2))
    sampled         = frame_paths[::sample_interval][:10]
    thumb_w         = 480
    thumb_h         = int(height * thumb_w / width)

    images_content = []
    for i, p in enumerate(sampled):
        images_content.append({"type": "image",
                                "image": Image.open(p).resize((thumb_w, thumb_h))})
        images_content.append({"type": "text", "text": f"[Frame {i}]"})

    messages = [{"role": "user", "content": images_content + [{"type": "text", "text": f"""
        You are an AI system for video scene analysis and ad placement.
        User request: {user_prompt}
        Frame dimensions: {width}×{height} pixels (thumbnails shown at {thumb_w}×{thumb_h})

        CRITICAL RULES:
        - If the user mentions "table", "desk", "counter" → surface_type MUST be "table"
        - If the user mentions "wall", "stone", "brick"  → surface_type MUST be "wall"
        - If the user mentions "billboard", "screen"     → surface_type MUST be "billboard"

        Return JSON only, no extra text:
        {{
          "best_frame_index": 0,
          "frame_reason": "reason",
          "surface_type": "wall or table or billboard or other",
          "surface": "description"
        }}
    """}]}]

    text_input      = qwen_processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    image_inputs, _ = process_vision_info(messages)
    inputs = qwen_processor(
        text=[text_input], images=image_inputs,
        padding=True, return_tensors="pt").to("cuda")

    with torch.no_grad():
        output_ids = qwen_model.generate(**inputs, max_new_tokens=150, do_sample=False)
    generated    = output_ids[:, inputs["input_ids"].shape[1]:]
    response_txt = qwen_processor.batch_decode(generated, skip_special_tokens=True)[0]
    raw          = re.sub(r"```json|```", "", response_txt).strip()

    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        match  = re.search(r"\{.*\}", raw, re.DOTALL)
        result = json.loads(match.group()) if match else {}

    chosen_idx   = min(result.get("best_frame_index", 0), len(sampled) - 1)
    best_path    = sampled[chosen_idx]
    best_idx     = frame_paths.index(best_path)
    surface_type = result.get("surface_type", "other")

    print(f"✅ Qwen → frame #{best_idx}, surface: {surface_type}")
    return {**state, "best_path": best_path, "best_idx": best_idx,
            "surface_type": surface_type, "qwen_result": result}


# ══════════════════════════════════════════════════════════════════
# NODE 4 — Grounding DINO Box Detection
# ══════════════════════════════════════════════════════════════════
def node_detect_surface(state: dict) -> dict:
    """Grounding DINO detects precise bounding box for target surface."""
    grounding_model, grounding_processor = registry.grounding
    frame_pil    = Image.open(state["best_path"]).convert("RGB")
    surface_type = state["surface_type"]
    orig_w, orig_h = state["orig_w"], state["orig_h"]
    query        = SURFACE_TO_QUERY.get(surface_type, "flat surface .")

    inputs = grounding_processor(images=frame_pil, text=query, return_tensors="pt")
    inputs = {
        k: v.to("cuda:0").to(torch.float32)
        if v.dtype in [torch.float16, torch.float32, torch.float64]
        else v.to("cuda:0")
        for k, v in inputs.items()
    }

    with torch.no_grad():
        outputs = grounding_model(**inputs)

    results = grounding_processor.post_process_grounded_object_detection(
        outputs, inputs["input_ids"], target_sizes=[(orig_h, orig_w)])[0]

    boxes  = results["boxes"].cpu().numpy()
    scores = results["scores"].cpu().numpy()

    if len(boxes) > 0:
        best_i = scores.argmax()
        x1, y1, x2, y2 = boxes[best_i]
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(orig_w, int(x2)), min(orig_h, int(y2))
        reason = f"DINO score: {scores[best_i]:.2f} | box: ({x1},{y1})→({x2},{y2})"
    else:
        cx, cy = orig_w // 2, orig_h // 2
        hw, hh = orig_w // 4, orig_h // 4
        x1, y1, x2, y2 = cx - hw, cy - hh, cx + hw, cy + hh
        reason = "No detection — centred fallback"

    quad = {"tl": [x1, y1], "tr": [x2, y1], "br": [x2, y2], "bl": [x1, y2]}
    print(f"✅ Grounding DINO: {reason}")
    return {**state, "quad": quad, "coords": quad_to_bbox(quad),
            "detection_reason": reason}


# ══════════════════════════════════════════════════════════════════
# NODE 5 — SD Inpainting on Best Frame
# ══════════════════════════════════════════════════════════════════
def node_inpaint_frame(state: dict) -> dict:
    """Run SD inpainting on the best frame."""
    registry.clear_cache()
    final, actual_coords = run_inpainting(
        state["best_path"], state["ad_path"],
        state["coords"], state["surface_type"],
        quad=state.get("quad"),
    )
    import cv2 as _cv2
    final_cv = _cv2.cvtColor(np.array(final), _cv2.COLOR_RGB2BGR)
    print("✅ Best frame inpainted")
    return {**state, "inpainted_frame": final, "inpainted_cv": final_cv,
            "coords": actual_coords}


# ══════════════════════════════════════════════════════════════════
# NODE 6 — OWL + SAM2 Tracking
# ══════════════════════════════════════════════════════════════════
def node_track_and_propagate(state: dict) -> dict:
    """OWLv2 detects foreground, SAM2 propagates masks across all frames."""
    frame_paths = state["frame_paths"]
    best_idx    = state["best_idx"]
    orig_h      = state["orig_h"]
    orig_w      = state["orig_w"]
    coords      = state["coords"]

    # Write JPEG frames for SAM2
    os.makedirs(SAM2_FRAMES_DIR, exist_ok=True)
    for fidx, fpath in enumerate(frame_paths):
        dst = f"{SAM2_FRAMES_DIR}/{fidx:05d}.jpg"
        if not os.path.exists(dst):
            cv2.imwrite(dst, cv2.imread(fpath), [cv2.IMWRITE_JPEG_QUALITY, 95])

    # OWLv2 foreground detection on best frame
    owl_model, owl_processor = registry.owl
    ref_bgr    = cv2.imread(frame_paths[best_idx])
    pil        = Image.fromarray(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB))
    inp        = owl_processor(text=[FOREGROUND_PROMPTS], images=pil, return_tensors="pt")
    inp        = {k: v.to("cuda:0") for k, v in inp.items()}
    with torch.no_grad():
        out = owl_model(**inp)
    tgt_sizes = torch.tensor([pil.size[::-1]], device="cuda:0")
    res = owl_processor.post_process_grounded_object_detection(
        out, threshold=OWL_THRESHOLD, target_sizes=tgt_sizes)[0]
    first_dets = [
        {"box": b.cpu().numpy().astype(int).tolist(),
         "score": float(s), "label": FOREGROUND_PROMPTS[int(l)]}
        for b, s, l in zip(res["boxes"], res["scores"], res["labels"])
    ]
    print(f"[OWLv2] {len(first_dets)} fg objects on best frame")

    # SAM2 propagation
    all_fg_masks        = {}
    all_billboard_masks = {}
    sam2 = registry.sam2

    try:
        inference_state = sam2.init_state(video_path=SAM2_FRAMES_DIR)
        sam2.reset_state(inference_state)

        quad       = state.get("quad")
        ad_corners = quad_to_corners_array(quad) if quad else \
                     np.float32([[coords["x1"], coords["y1"]],
                                 [coords["x2"], coords["y1"]],
                                 [coords["x2"], coords["y2"]],
                                 [coords["x1"], coords["y2"]]])
        ad_box = np.array([ad_corners[:, 0].min(), ad_corners[:, 1].min(),
                           ad_corners[:, 0].max(), ad_corners[:, 1].max()], dtype=np.float32)
        sam2.add_new_points_or_box(inference_state, best_idx, 99, box=ad_box)

        for obj_id, det in enumerate(first_dets):
            sam2.add_new_points_or_box(inference_state, best_idx, obj_id,
                                       box=np.array(det["box"], dtype=np.float32))

        print(f"[SAM2] Propagating across {len(frame_paths)} frames...")
        for fr_s, obj_ids, mask_logits in sam2.propagate_in_video(inference_state):
            fg_combined = np.zeros((orig_h, orig_w), dtype=np.uint8)
            for i, oid in enumerate(obj_ids):
                raw  = (mask_logits[i][0] > 0.0).cpu().numpy()
                m_u8 = (raw.astype(np.uint8) * 255)
                m_u8 = cv2.resize(m_u8, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
                if oid == 99:
                    all_billboard_masks[fr_s] = m_u8
                else:
                    fg_combined = np.maximum(fg_combined, m_u8)
            all_fg_masks[fr_s] = fg_combined
            if fr_s % 50 == 0:
                print(f"  SAM2 frame {fr_s}/{len(frame_paths)}")
        print(f"✅ SAM2 done — {len(all_billboard_masks)} ad masks")
    except Exception as e:
        print(f"⚠️  SAM2 failed ({e}) — OWLv2 fallback")

    # OWLv2 keyframe scan
    keyframe_dets = {best_idx: first_dets}
    kf_list = list(range(best_idx, len(frame_paths), OWL_EVERY_N_FRAMES))
    for kidx in kf_list:
        if kidx == best_idx:
            continue
        bgr  = cv2.imread(frame_paths[kidx])
        pil_ = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        inp_ = owl_processor(text=[FOREGROUND_PROMPTS], images=pil_, return_tensors="pt")
        inp_ = {k: v.to("cuda:0") for k, v in inp_.items()}
        with torch.no_grad():
            out_ = owl_model(**inp_)
        tgt_ = torch.tensor([pil_.size[::-1]], device="cuda:0")
        res_ = owl_processor.post_process_grounded_object_detection(
            out_, threshold=OWL_THRESHOLD, target_sizes=tgt_)[0]
        keyframe_dets[kidx] = [
            {"box": b.cpu().numpy().astype(int).tolist(),
             "score": float(s), "label": FOREGROUND_PROMPTS[int(l)]}
            for b, s, l in zip(res_["boxes"], res_["scores"], res_["labels"])
        ]

    return {**state, "all_fg_masks": all_fg_masks,
            "all_billboard_masks": all_billboard_masks,
            "keyframe_dets": keyframe_dets}


# ══════════════════════════════════════════════════════════════════
# NODE 7 — Composite All Frames
# ══════════════════════════════════════════════════════════════════
def node_composite_frames(state: dict) -> dict:
    """Apply ad composite to all frames with tracking."""
    frame_paths         = state["frame_paths"]
    fps                 = state["fps"]
    best_idx            = state["best_idx"]
    coords              = state["coords"]
    surface_type        = state["surface_type"]
    orig_h, orig_w      = state["orig_h"], state["orig_w"]
    all_fg_masks        = state["all_fg_masks"]
    all_billboard_masks = state["all_billboard_masks"]
    keyframe_dets       = state["keyframe_dets"]
    inpainted_cv        = state["inpainted_cv"]
    ad_path             = state["ad_path"]
    quad                = state.get("quad")

    x1, y1 = coords["x1"], coords["y1"]
    x2, y2 = coords["x2"], coords["y2"]
    fade_frames  = int(fps * 0.4)
    total_frames = len(frame_paths)

    ad_video_frames = load_ad_frames(ad_path)
    ad_cv = cv2.imread(ad_path) if ad_video_frames is None else ad_video_frames[0]

    ad_no_bg = None
    if surface_type == "table":
        actual_ad_path = ad_path
        if os.path.splitext(ad_path)[1].lower() in [".mp4", ".avi", ".mov", ".mkv"]:
            actual_ad_path = AD_FIRST_FRAME
        ad_no_bg = remove_background(actual_ad_path)

    # Helper: get fg mask
    def _fg_mask(fidx):
        if fidx in all_fg_masks:
            return all_fg_masks[fidx]
        if keyframe_dets:
            closest = min(keyframe_dets, key=lambda k: abs(k - fidx))
            return dets_to_mask_simple(keyframe_dets[closest], orig_h, orig_w)
        return np.zeros((orig_h, orig_w), dtype=np.uint8)

    # Helper: get ad corners
    init_quad    = quad
    init_corners = quad_to_corners_array(init_quad) if init_quad else \
                   np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    prev_corners = init_corners.copy()

    def _ad_corners(fidx):
        nonlocal prev_corners
        bm = all_billboard_masks.get(fidx)
        if bm is not None and bm.any():
            c = get_corners_from_mask(bm)
            if c is not None:
                prev_corners = c
                return c, bm
        return prev_corners, None

    # Determine ad visible range
    if all_billboard_masks:
        visible = sorted([f for f, m in all_billboard_masks.items() if m.any()])
        if visible:
            ad_start = max(best_idx, visible[0]) + int(fps * 0.1)
            ad_end   = visible[-1]
        else:
            ad_start, ad_end = best_idx + int(fps * 0.1), best_idx
    else:
        ad_start, ad_end = best_idx + int(fps * 0.1), best_idx

    ad_start = max(0, min(ad_start, total_frames - 1))
    ad_end   = max(0, min(ad_end, total_frames - 1))
    ad_total = max(ad_end - ad_start, 1)
    print(f"✅ Ad range: frames {ad_start}→{ad_end} ({ad_total/fps:.1f}s)")

    src_pts_ad = np.float32([
        [0, 0], [ad_cv.shape[1], 0],
        [ad_cv.shape[1], ad_cv.shape[0]], [0, ad_cv.shape[0]],
    ])

    composited = {best_idx: inpainted_cv}

    for frame_idx in range(ad_start, ad_end + 1):
        frame_bgr = cv2.imread(frame_paths[frame_idx])
        if frame_bgr is None:
            continue
        h_f, w_f = frame_bgr.shape[:2]

        if ad_video_frames is not None:
            ad_cv = ad_video_frames[(frame_idx - ad_start) % len(ad_video_frames)]
            src_pts_ad = np.float32([
                [0, 0], [ad_cv.shape[1], 0],
                [ad_cv.shape[1], ad_cv.shape[0]], [0, ad_cv.shape[0]],
            ])

        corners, bill_mask_f = _ad_corners(frame_idx)
        H2, _ = cv2.findHomography(src_pts_ad, corners)
        if H2 is None:
            continue
        warped = cv2.warpPerspective(ad_cv, H2, (w_f, h_f))

        if bill_mask_f is not None and bill_mask_f.any():
            mask = cv2.resize(bill_mask_f, (w_f, h_f), interpolation=cv2.INTER_LINEAR)
        else:
            mask = np.zeros((h_f, w_f), dtype=np.uint8)
            cv2.fillPoly(mask, [corners.astype(np.int32).reshape(-1, 1, 2)], 255)
        mask = cv2.GaussianBlur(mask, (21, 21), 0)

        i = frame_idx - ad_start
        if i < fade_frames:
            fade = i / fade_frames
        elif i > ad_total - fade_frames:
            fade = max(0.0, (ad_total - i) / fade_frames)
        else:
            fade = 1.0

        alpha = (mask.astype(np.float32) / 255.0) * fade
        alpha = np.stack([alpha] * 3, axis=-1)

        if surface_type == "wall":
            warped_lit = match_lighting(frame_bgr, warped, mask)
            blended    = blend_ad_with_wall(frame_bgr, warped_lit, mask, blend_strength=0.2)
            blended    = (frame_bgr.astype(np.float32) * (1 - alpha) +
                          blended.astype(np.float32) * alpha).astype(np.uint8)
        else:
            blended = (frame_bgr.astype(np.float32) * (1 - alpha) +
                       warped.astype(np.float32) * alpha).astype(np.uint8)

        if surface_type == "table" and ad_no_bg is not None:
            bw  = int(np.linalg.norm(corners[1] - corners[0]))
            bh  = int(np.linalg.norm(corners[2] - corners[1]))
            cxp = int(np.mean(corners[:, 0]))
            cyp = int(np.mean(corners[:, 1]))
            pil = ad_no_bg.copy()
            pil.thumbnail((bw, bh), Image.LANCZOS)
            aw, ah = pil.size
            px = max(0, min(cxp - aw // 2, w_f - aw))
            py = max(0, min(cyp + bh // 2 - ah, h_f - ah))
            if fade < 1.0:
                aa = (np.array(pil.split()[3]) * fade).astype(np.uint8)
                pil_f = pil.copy()
                pil_f.putalpha(Image.fromarray(aa))
            else:
                pil_f = pil
            fp = Image.fromarray(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)).convert("RGBA")
            fp.paste(pil_f, (px, py), pil_f)
            blended = cv2.cvtColor(np.array(fp.convert("RGB")), cv2.COLOR_RGB2BGR)

        fg = _fg_mask(frame_idx)
        if fg.any():
            fg_f = cv2.GaussianBlur(fg.astype(np.float32) / 255.0, (11, 11), 0)
            fg_3 = np.stack([fg_f] * 3, axis=-1)
            blended = (blended.astype(np.float32) * (1 - fg_3) +
                       frame_bgr.astype(np.float32) * fg_3).astype(np.uint8)

        composited[frame_idx] = blended

    return {**state, "composited_frames": composited,
            "ad_start": ad_start, "ad_total": ad_total}


# ══════════════════════════════════════════════════════════════════
# NODE 8 — Write Frames + Encode Video
# ══════════════════════════════════════════════════════════════════
def node_encode_video(state: dict) -> dict:
    """Write all frames to disk and encode final video with FFmpeg."""
    frame_paths      = state["frame_paths"]
    composited       = state["composited_frames"]
    fps              = state["fps"]
    ad_start         = state["ad_start"]
    ad_total         = state["ad_total"]
    video_path       = state["video_path"]

    os.makedirs(FINAL_FRAMES_DIR, exist_ok=True)
    for idx, path in enumerate(frame_paths):
        if idx in composited:
            fr = composited[idx].copy()
            fr = draw_circular_popup_hq(fr, idx - ad_start, ad_total)
        else:
            fr = cv2.imread(path)
        cv2.imwrite(f"{FINAL_FRAMES_DIR}/frame_{idx:06d}.png", fr)

    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(fps),
        "-i", f"{FINAL_FRAMES_DIR}/frame_%06d.png",
        "-i", video_path,
        "-map", "0:v", "-map", "1:a?",
        "-c:v", "libx264", "-crf", "18", "-preset", "fast",
        "-c:a", "aac", "-shortest", OUTPUT_VIDEO,
    ], check=True)

    print(f"✅ Video saved → {OUTPUT_VIDEO}")
    return {**state, "output_path": OUTPUT_VIDEO}
