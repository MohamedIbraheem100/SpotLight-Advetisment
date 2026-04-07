"""
SpotLight — Central Configuration
All constants, surface configs, and device settings live here.
"""
import subprocess
import torch

# ── GPU Device Assignment ──────────────────────────────────────────
def _detect_gpus() -> int:
    out = subprocess.run(
        "nvidia-smi --query-gpu=index --format=csv,noheader",
        shell=True, capture_output=True, text=True,
    ).stdout.strip()
    return len(out.splitlines()) if out else 0


GPU_COUNT    = _detect_gpus()
QWEN_DEVICE  = "cuda:0"
SD_DEVICE    = "cuda:1" if GPU_COUNT >= 2 else "cuda:0"
SAM2_DEVICE  = "cuda:1" if GPU_COUNT >= 2 else "cuda:0"

# ── Model IDs ─────────────────────────────────────────────────────
QWEN_MODEL_ID        = "Qwen/Qwen2.5-VL-7B-Instruct"
GROUNDING_MODEL_ID   = "IDEA-Research/grounding-dino-base"
SD_MODEL_ID          = "runwayml/stable-diffusion-inpainting"
OWL_MODEL_ID         = "google/owlv2-base-patch16-ensemble"
SAM2_CONFIG          = "sam2_hiera_s.yaml"
SAM2_CHECKPOINT      = "checkpoints/sam2_hiera_small.pt"

# ── Working Directories ───────────────────────────────────────────
FRAMES_DIR       = "/kaggle/working/frames"
FINAL_FRAMES_DIR = "/kaggle/working/final_frames"
SAM2_FRAMES_DIR  = "/kaggle/working/sam2_frames"
OUTPUT_VIDEO     = "/kaggle/working/final_video_with_ad.mp4"
INPAINTED_FRAME  = "/kaggle/working/inpainted_frame.png"
AD_FIRST_FRAME   = "/kaggle/working/ad_first_frame.png"
INPUT_VIDEO      = "/kaggle/working/input_video.mp4"

# ── OWL / SAM2 Detection ─────────────────────────────────────────
FOREGROUND_PROMPTS = [
    "a person", "a human", "a tree", "a pole",
    "a car", "a bicycle", "a motorcycle", "a bus",
    "a traffic light", "a street sign", "a column",
]
OWL_THRESHOLD      = 0.15
OWL_EVERY_N_FRAMES = 8

# ── Surface Config ────────────────────────────────────────────────
SURFACE_CONFIG = {
    "billboard": {
        "prompt": (
            "advertisement displayed on digital billboard screen, "
            "vivid colors, bright LED display, sharp edges, "
            "realistic screen glow, photorealistic, 8k"
        ),
        "negative": "blurry, floating, misaligned, dark, dim, flat",
        "strength": 0.95, "guidance": 8.0,
        "blur_radius": 2, "use_shadow": False, "use_perspective": True,
    },
    "wall": {
        "prompt": (
            "advertisement painted directly on ancient stone wall like graffiti, "
            "wall texture and stone visible through the image, "
            "depth matching the wall surface, integrated into the stone, "
            "matching warm dim lighting, photorealistic, cinematic"
        ),
        "negative": "floating, glowing edges, bad quality, blurry, unrealistic lighting",
        "strength": 0.99, "guidance": 9.0,
        "blur_radius": 6, "use_shadow": False, "use_perspective": True,
    },
    "table": {
        "prompt": (
            "product placed naturally on table surface, "
            "realistic shadow underneath, matching ambient lighting, "
            "professional product photography, photorealistic, 8k"
        ),
        "negative": "floating, no shadow, hovering, unrealistic, bad quality, blurry",
        "strength": 0.75, "guidance": 8.5,
        "blur_radius": 3, "use_shadow": True, "use_perspective": False,
    },
    "other": {
        "prompt": (
            "advertisement seamlessly integrated into scene, "
            "matching lighting and perspective, photorealistic"
        ),
        "negative": "floating, unrealistic, bad quality, blurry",
        "strength": 0.97, "guidance": 8.5,
        "blur_radius": 5, "use_shadow": False, "use_perspective": True,
    },
}

SURFACE_TO_QUERY = {
    "billboard": "billboard . screen . display . sign .",
    "wall":      "wall . stone wall . brick wall .",
    "table":     "table . desk . counter . surface .",
    "other":     "flat surface . area . panel .",
}
