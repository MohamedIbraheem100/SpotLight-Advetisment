"""
SpotLight — Installation Script
Run this first before anything else.
"""
import subprocess
import sys
import os


def run(cmd: str, desc: str = ""):
    print(f"  {'→ ' + desc if desc else cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  ⚠️  Warning: {result.stderr[:200]}")
    return result.returncode == 0


def main():
    print("=" * 60)
    print("  SpotLight — Installing dependencies")
    print("=" * 60)

    print("\n[1/6] Core ML libs...")
    run('pip install -q "bitsandbytes>=0.43.0"', "bitsandbytes")
    run("pip install -q transformers accelerate", "transformers")
    run("pip install -q diffusers", "diffusers")

    print("\n[2/6] Vision libs...")
    run("pip install -q qwen-vl-utils", "qwen-vl-utils")
    run("pip install -q rembg[gpu]", "rembg")
    run("pip install -q opencv-python-headless pillow", "opencv + pillow")

    print("\n[3/6] SAM2...")
    run(
        "pip install -q git+https://github.com/facebookresearch/sam2.git",
        "sam2",
    )

    print("\n[4/6] LangGraph + LangChain...")
    run("pip install -q langgraph langchain langchain-core", "langgraph")

    print("\n[5/6] UI + utilities...")
    run("pip install -q gradio nest-asyncio", "gradio")
    run("pip install -q imageio imageio-ffmpeg", "imageio")

    print("\n[6/6] SAM2 checkpoint...")
    os.makedirs("checkpoints", exist_ok=True)
    ckpt = "checkpoints/sam2_hiera_small.pt"
    if not os.path.exists(ckpt):
        run(
            f"wget -q -O {ckpt} "
            "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt",
            "sam2_hiera_small.pt",
        )
    else:
        print("  ✓ Checkpoint already exists")

    print("\n✅ All dependencies installed!\n")


if __name__ == "__main__":
    main()
