"""
SpotLight — Compositing & Inpainting
Perspective warp, table placement, and SD polish.
"""
from __future__ import annotations
import os
import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter, ImageDraw

from config import SURFACE_CONFIG, SD_DEVICE
from core.functions import (
    quad_to_bbox, quad_to_corners_array, match_lighting,
    blend_ad_with_wall, remove_background, create_shadow,
)
from core.models import registry


# ── Perspective Composite ─────────────────────────────────────────
def prepare_composite_perspective(frame_path: str, ad_path: str,
                                   quad: dict, surface_type: str) -> tuple:
    frame_bgr = cv2.imread(frame_path)
    h_f, w_f  = frame_bgr.shape[:2]
    ad_img    = cv2.imread(ad_path)
    if ad_img is None:
        raise ValueError(f"Cannot read ad image: {ad_path}")
    ad_h, ad_w = ad_img.shape[:2]

    src_pts = np.float32([[0, 0], [ad_w, 0], [ad_w, ad_h], [0, ad_h]])
    dst_pts = quad_to_corners_array(quad)
    H, _    = cv2.findHomography(src_pts, dst_pts)
    warped  = cv2.warpPerspective(ad_img, H, (w_f, h_f))

    mask     = np.zeros((h_f, w_f), dtype=np.uint8)
    cv2.fillPoly(mask, [dst_pts.astype(np.int32).reshape(-1, 1, 2)], 255)
    blur_r   = SURFACE_CONFIG[surface_type]["blur_radius"]
    mask_soft = cv2.GaussianBlur(mask, (blur_r * 2 + 1, blur_r * 2 + 1), 0)

    warped_lit = match_lighting(frame_bgr, warped, mask)
    if surface_type == "wall":
        composited_bgr = blend_ad_with_wall(frame_bgr, warped_lit, mask_soft)
    else:
        alpha = mask_soft.astype(np.float32) / 255.0
        alpha = np.stack([alpha] * 3, axis=-1)
        composited_bgr = (
            frame_bgr.astype(np.float32) * (1 - alpha) +
            warped_lit.astype(np.float32) * alpha
        ).astype(np.uint8)

    composited_rgb = cv2.cvtColor(composited_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(composited_rgb), dst_pts


# ── Table Composite ───────────────────────────────────────────────
def prepare_composite_table(frame_path: str, ad_path: str, coords: dict) -> tuple:
    frame = Image.open(frame_path).convert("RGBA")
    x1, y1, x2, y2 = coords["x1"], coords["y1"], coords["x2"], coords["y2"]
    target_w, target_h = x2 - x1, y2 - y1

    print("⏳ Removing ad background for table...")
    ad = remove_background(ad_path)
    ad.thumbnail((target_w, target_h), Image.LANCZOS)
    ad_w, ad_h = ad.size
    px = x1 + (target_w - ad_w) // 2
    py = y2 - ad_h

    shadow   = create_shadow(ad, strength=0.5, blur=15)
    offset_y = int(ad_h * 0.1)
    frame.paste(shadow, (px, py + offset_y), shadow)
    frame.paste(ad, (px, py), ad)

    actual_coords = {"x1": px, "y1": py, "x2": px + ad_w, "y2": py + ad_h}
    return frame.convert("RGB"), actual_coords


# ── SD Polish (border blending) ───────────────────────────────────
def _apply_sd_polish(composite_pil: Image.Image, frame: Image.Image,
                     actual_coords: dict, config: dict) -> Image.Image:
    try:
        sd_w  = (frame.width  // 64) * 64
        sd_h  = (frame.height // 64) * 64
        comp  = composite_pil.resize((sd_w, sd_h), Image.LANCZOS)
        sx, sy = sd_w / frame.width, sd_h / frame.height
        x1, y1 = actual_coords["x1"], actual_coords["y1"]
        x2, y2 = actual_coords["x2"], actual_coords["y2"]
        border  = max(20, min(40, (x2 - x1) // 8))

        mask_sd = Image.new("L", (sd_w, sd_h), 0)
        draw    = ImageDraw.Draw(mask_sd)
        draw.rectangle([int((x1-border)*sx), int((y1-border)*sy),
                        int((x2+border)*sx), int((y2+border)*sy)], fill=255)
        draw.rectangle([int((x1+border)*sx), int((y1+border)*sy),
                        int((x2-border)*sx), int((y2-border)*sy)], fill=0)
        mask_sd = mask_sd.filter(ImageFilter.GaussianBlur(radius=6))

        with torch.autocast("cuda"):
            sd_out = registry.sd_pipe(
                prompt=config["prompt"],
                negative_prompt=config["negative"],
                image=comp,
                mask_image=mask_sd,
                strength=config["strength"],
                guidance_scale=config["guidance"],
                num_inference_steps=50,
            ).images[0]

        sd_full = sd_out.resize((frame.width, frame.height), Image.LANCZOS)
        blend   = Image.new("L", (frame.width, frame.height), 0)
        from PIL import ImageDraw as _ID
        _ID.Draw(blend).rectangle([x1 - border, y1 - border,
                                    x2 + border, y2 + border], fill=255)
        _ID.Draw(blend).rectangle([x1 + border, y1 + border,
                                    x2 - border, y2 - border], fill=0)
        blend = blend.filter(ImageFilter.GaussianBlur(radius=config["blur_radius"]))
        return Image.composite(sd_full, composite_pil, blend)
    except Exception as e:
        print(f"⚠️  SD polish skipped ({e})")
        return composite_pil


# ── Main Inpainting Entry Point ───────────────────────────────────
def run_inpainting(frame_path: str, ad_path: str, coords: dict,
                   surface_type: str, quad: dict | None = None) -> tuple:
    config = SURFACE_CONFIG.get(surface_type, SURFACE_CONFIG["other"])
    frame  = Image.open(frame_path).convert("RGB")

    # Resolve first frame if ad is video
    actual_ad_path = ad_path
    ext = os.path.splitext(ad_path)[1].lower()
    if ext in [".mp4", ".avi", ".mov", ".mkv"]:
        cap = cv2.VideoCapture(ad_path)
        ret, first_frame = cap.read()
        cap.release()
        if ret:
            from config import AD_FIRST_FRAME
            actual_ad_path = AD_FIRST_FRAME
            cv2.imwrite(actual_ad_path, first_frame)

    # ── Perspective path ───────────────────────────────────────────
    if config["use_perspective"] and quad is not None:
        composite_pil, _ = prepare_composite_perspective(
            frame_path, actual_ad_path, quad, surface_type)
        actual_coords = quad_to_bbox(quad)
        final = _apply_sd_polish(composite_pil, frame, actual_coords, config)
        from config import INPAINTED_FRAME
        final.save(INPAINTED_FRAME)
        return final, actual_coords

    # ── Table path ─────────────────────────────────────────────────
    if surface_type == "table":
        composite_pil, actual_coords = prepare_composite_table(
            frame_path, actual_ad_path, coords)

        sd_w = (frame.width  // 64) * 64
        sd_h = (frame.height // 64) * 64
        comp = composite_pil.resize((sd_w, sd_h), Image.LANCZOS)
        sx, sy = sd_w / frame.width, sd_h / frame.height
        x1, y1 = actual_coords["x1"], actual_coords["y1"]
        x2, y2 = actual_coords["x2"], actual_coords["y2"]
        pad = 20
        mask_sd = Image.new("L", (sd_w, sd_h), 0)
        ImageDraw.Draw(mask_sd).rectangle([
            int((x1 - pad) * sx), int((y1 - pad) * sy),
            int((x2 + pad) * sx), int((y2 + pad) * sy)
        ], fill=255)
        mask_sd = mask_sd.filter(ImageFilter.GaussianBlur(radius=8))

        with torch.autocast("cuda"):
            sd_out = registry.sd_pipe(
                prompt=config["prompt"], negative_prompt=config["negative"],
                image=comp, mask_image=mask_sd,
                strength=config["strength"], guidance_scale=config["guidance"],
                num_inference_steps=50,
            ).images[0]

        sd_full    = sd_out.resize((frame.width, frame.height), Image.LANCZOS)
        blend_mask = Image.new("L", (frame.width, frame.height), 0)
        ImageDraw.Draw(blend_mask).rectangle([x1, y1, x2, y2], fill=255)
        blend_mask = blend_mask.filter(ImageFilter.GaussianBlur(radius=config["blur_radius"]))

        ad_real   = remove_background(actual_ad_path)
        ad_real   = ad_real.resize((x2 - x1, y2 - y1), Image.LANCZOS)
        ad_canvas = Image.new("RGBA", (frame.width, frame.height), (0, 0, 0, 0))
        ad_canvas.paste(ad_real, (x1, y1), ad_real)
        final = Image.alpha_composite(
            Image.composite(sd_full, composite_pil, blend_mask).convert("RGBA"),
            ad_canvas
        ).convert("RGB")

        from config import INPAINTED_FRAME
        final.save(INPAINTED_FRAME)
        return final, actual_coords

    # ── Fallback ───────────────────────────────────────────────────
    ad_real = Image.open(actual_ad_path).convert("RGBA")
    x1, y1, x2, y2 = coords["x1"], coords["y1"], coords["x2"], coords["y2"]
    ad_real = ad_real.resize((x2 - x1, y2 - y1), Image.LANCZOS)
    final   = frame.copy()
    final.paste(ad_real.convert("RGB"), (x1, y1))
    from config import INPAINTED_FRAME
    final.save(INPAINTED_FRAME)
    return final, coords
