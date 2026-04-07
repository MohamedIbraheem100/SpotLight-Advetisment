"""
SpotLight — Core Image Processing Functions
All OpenCV, PIL, and compositing logic.
"""
from __future__ import annotations
import os
import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageDraw, ImageFont
from io import BytesIO
from rembg import remove

from config import SURFACE_CONFIG


# ── Background Removal ────────────────────────────────────────────
def remove_background(ad_path: str) -> Image.Image:
    with open(ad_path, "rb") as f:
        output_bytes = remove(f.read())
    return Image.open(BytesIO(output_bytes)).convert("RGBA")


# ── Shadow ────────────────────────────────────────────────────────
def create_shadow(product_img: Image.Image, strength: float = 0.5, blur: int = 12) -> Image.Image:
    alpha  = product_img.split()[3] if product_img.mode == "RGBA" \
             else Image.new("L", product_img.size, 255)
    shadow = Image.new("RGBA", product_img.size, (0, 0, 0, 0))
    layer  = Image.new("RGBA", product_img.size, (0, 0, 0, int(255 * strength)))
    shadow.paste(layer, mask=alpha)
    return shadow.filter(ImageFilter.GaussianBlur(radius=blur))


# ── Lighting & Blending ───────────────────────────────────────────
def match_lighting(frame_bgr: np.ndarray, warped_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    mask_bool = mask > 127
    if not mask_bool.any():
        return warped_bgr
    scene_brightness = frame_bgr[mask_bool].mean()
    ad_brightness    = warped_bgr[mask_bool].mean()
    if ad_brightness == 0:
        return warped_bgr
    ratio    = np.clip(scene_brightness / ad_brightness, 0.3, 1.5)
    return np.clip(warped_bgr.astype(np.float32) * ratio, 0, 255).astype(np.uint8)


def blend_ad_with_wall(frame_bgr: np.ndarray, warped_bgr: np.ndarray,
                       mask: np.ndarray, blend_strength: float = 0.72) -> np.ndarray:
    frame_f  = frame_bgr.astype(np.float32)  / 255.0
    warped_f = warped_bgr.astype(np.float32) / 255.0
    mask_f   = mask.astype(np.float32)       / 255.0
    mask_3   = np.stack([mask_f] * 3, axis=-1)
    multiplied = np.clip(frame_f * warped_f * 2.0, 0, 1)
    blended_ad = (1 - blend_strength) * warped_f + blend_strength * multiplied
    result     = frame_f * (1 - mask_3) + blended_ad * mask_3
    return (np.clip(result, 0, 1) * 255).astype(np.uint8)


# ── Quad / Box Utilities ──────────────────────────────────────────
def quad_to_bbox(quad: dict) -> dict:
    xs = [quad["tl"][0], quad["tr"][0], quad["br"][0], quad["bl"][0]]
    ys = [quad["tl"][1], quad["tr"][1], quad["br"][1], quad["bl"][1]]
    return {"x1": int(min(xs)), "y1": int(min(ys)),
            "x2": int(max(xs)), "y2": int(max(ys))}


def bbox_to_quad(coords: dict) -> dict:
    x1, y1, x2, y2 = coords["x1"], coords["y1"], coords["x2"], coords["y2"]
    return {"tl": [x1, y1], "tr": [x2, y1], "br": [x2, y2], "bl": [x1, y2]}


def quad_to_corners_array(quad: dict) -> np.ndarray:
    return np.float32([quad["tl"], quad["tr"], quad["br"], quad["bl"]])


def get_corners_from_mask(mask: np.ndarray) -> np.ndarray | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt     = max(contours, key=cv2.contourArea)
    epsilon = 0.02 * cv2.arcLength(cnt, True)
    approx  = cv2.approxPolyDP(cnt, epsilon, True)
    if len(approx) == 4:
        pts = approx.reshape(4, 2).astype(np.float32)
    else:
        rx, ry, rw, rh = cv2.boundingRect(cnt)
        pts = np.array([[rx, ry], [rx+rw, ry], [rx+rw, ry+rh], [rx, ry+rh]], dtype=np.float32)
    s    = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(diff)],
                     pts[np.argmax(s)], pts[np.argmax(diff)]], dtype=np.float32)


# ── Frame Drawing ─────────────────────────────────────────────────
def draw_quad_on_frame(frame_path: str, quad: dict, color: tuple = (0, 229, 100)) -> Image.Image:
    frame = cv2.cvtColor(cv2.imread(frame_path), cv2.COLOR_BGR2RGB)
    pts   = np.int32([quad["tl"], quad["tr"], quad["br"], quad["bl"]])
    cv2.polylines(frame, [pts.reshape(-1, 1, 2)], isClosed=True, color=color, thickness=3)
    for pt in pts:
        cv2.circle(frame, tuple(pt), 7, color, -1)
    tl = quad["tl"]
    w  = int(np.linalg.norm(np.array(quad["tr"]) - np.array(quad["tl"])))
    h  = int(np.linalg.norm(np.array(quad["bl"]) - np.array(quad["tl"])))
    cv2.putText(frame, f"AI Quad  {w}x{h}px", (tl[0], max(tl[1] - 12, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    return Image.fromarray(frame)


def draw_box_on_frame(frame_path: str, coords: dict, color: tuple = (0, 229, 100)) -> Image.Image:
    frame = cv2.cvtColor(cv2.imread(frame_path), cv2.COLOR_BGR2RGB)
    x1, y1, x2, y2 = coords["x1"], coords["y1"], coords["x2"], coords["y2"]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    corner_len = max(15, (x2 - x1) // 8)
    for cx, cy in [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]:
        dx = corner_len if cx == x1 else -corner_len
        dy = corner_len if cy == y1 else -corner_len
        cv2.line(frame, (cx, cy), (cx + dx, cy), color, 4)
        cv2.line(frame, (cx, cy), (cx, cy + dy), color, 4)
    cv2.putText(frame, f"AI Suggestion  {x2-x1}×{y2-y1}px",
                (x1, max(y1 - 12, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    return Image.fromarray(frame)


# ── Ad Media Loading ──────────────────────────────────────────────
def load_ad_frames(ad_path: str) -> list | None:
    ext = os.path.splitext(ad_path)[1].lower()
    if ext in [".mp4", ".avi", ".mov", ".mkv"]:
        cap, frames = cv2.VideoCapture(ad_path), []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
        print(f"✅ Ad video loaded: {len(frames)} frames")
        return frames
    return None


# ── Watermark ─────────────────────────────────────────────────────
def draw_circular_popup_hq(frame_bgr: np.ndarray, frame_i: int,
                            total_ad_frames: int, fade_frames: int = 8) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if frame_i < fade_frames:
        alpha = frame_i / fade_frames
    elif frame_i > total_ad_frames - fade_frames:
        alpha = max(0.0, (total_ad_frames - frame_i) / fade_frames)
    else:
        alpha = 1.0
    if alpha <= 0:
        return frame_bgr

    radius = int(min(h, w) * 0.09)
    margin = int(radius * 0.5)
    cx, cy = margin + radius, h - margin - radius

    frame_pil   = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    popup_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw        = ImageDraw.Draw(popup_layer)
    border      = max(2, radius // 20)
    draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius],
                 outline=(255, 255, 255, int(255 * alpha)), width=border)
    inner = radius - border - 1
    draw.ellipse([cx - inner, cy - inner, cx + inner, cy + inner],
                 fill=(15, 15, 15, int(210 * alpha)))
    try:
        font_small = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", max(12, radius // 4))
        font_big   = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", max(16, radius // 3))
    except Exception:
        font_small = font_big = ImageFont.load_default()
    text_color = (255, 255, 255, int(255 * alpha))
    for text, font, dy in [("this ad by", font_small, -int(radius * 0.2)),
                            ("SpotLight",  font_big,    int(radius * 0.3))]:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw   = bbox[2] - bbox[0]
        draw.text((cx - tw // 2, cy + dy), text, font=font, fill=text_color)
    frame_pil = Image.alpha_composite(frame_pil, popup_layer)
    return cv2.cvtColor(np.array(frame_pil.convert("RGB")), cv2.COLOR_RGB2BGR)


# ── Mask Utils ────────────────────────────────────────────────────
def dets_to_mask_simple(dets: list, H: int, W: int) -> np.ndarray:
    mask = np.zeros((H, W), dtype=np.uint8)
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        mask[max(0, y1):min(H, y2), max(0, x1):min(W, x2)] = 255
    return mask
