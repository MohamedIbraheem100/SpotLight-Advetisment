# SpotLight 🎯

**AI-powered advertisement insertion** — seamlessly integrates ads into videos, films, football matches, and any scene using computer vision and generative AI.

---

## How It Works

```
Scene Video + Ad + Prompt
        ↓
Qwen 2.5 VL  →  Scene analysis & best frame selection
        ↓
Grounding DINO  →  Precise surface detection
        ↓
Homography (OpenCV)  →  Perspective warp
        ↓
OWLv2 + SAM2  →  Foreground tracking across all frames
        ↓
SD Inpainting  →  Edge blending & texture integration
        ↓
FFmpeg  →  Final video output
```

---

## Project Structure

```
spotlight/
├── install.py          # Run first — installs all dependencies
├── main.py             # Entry point (UI or CLI)
├── config.py           # All constants, surface configs, device settings
│
├── agents/
│   ├── nodes.py        # LangGraph agent nodes (one per pipeline step)
│   └── graph.py        # LangGraph workflow definition & state schema
│
├── core/
│   ├── models.py       # Model registry — lazy loading & VRAM management
│   ├── functions.py    # CV & image processing utilities
│   └── inpainting.py   # Compositing & SD inpainting logic
│
└── ui/
    └── app.py          # Gradio web interface
```

---

## Setup (Kaggle T4 x2)

```python
# Cell 1 — Install
!python install.py

# Cell 2 — Launch UI
!python main.py

# Or CLI mode
!python main.py --cli scene.mp4 ad.png "place the ad on the stone wall"
```

---

## Surface Types

| Surface | Technique | ControlNet |
|---|---|---|
| Flat wall / billboard | Homography + SD inpaint | M-LSD |
| Textured wall (stone/brick) | Homography + depth warp | M-LSD + Depth |
| Digital screen / TV | Homography only | None |
| Football pitch / grass | Homography + alpha blend | Depth |
| Curved surface | Cylindrical warp | Depth + Normal |

---

## GPU Layout (T4 x2)

```
cuda:0 → Qwen 2.5 VL 7B (4-bit ~5GB) + Grounding DINO + OWLv2
cuda:1 → SD Inpainting + SAM2
```

---

## Models Used

| Model | Purpose |
|---|---|
| `Qwen/Qwen2.5-VL-7B-Instruct` | Scene analysis & frame selection |
| `IDEA-Research/grounding-dino-base` | Surface box detection |
| `runwayml/stable-diffusion-inpainting` | Edge blending |
| `google/owlv2-base-patch16-ensemble` | Foreground object detection |
| `facebook/sam2-hiera-small` | Pixel-accurate video tracking |

---

## Pipeline (LangGraph)

```
env_check → extract_frames → qwen_analyze → detect_surface
         → inpaint_frame → track_and_propagate
         → composite_frames → encode_video
```

---

Built with Qwen 2.5 VL · Grounding DINO · SAM2 · Stable Diffusion · LangGraph
