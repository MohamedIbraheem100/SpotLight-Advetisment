"""
SpotLight — Main Entry Point
Run this after install.py to start the application.

Usage:
    python main.py                        # Launch Gradio UI
    python main.py --cli video.mp4 ad.png "place on wall"   # CLI mode
"""
import argparse
import sys


def launch_ui():
    from ui.app import build_ui
    demo = build_ui()
    demo.launch(share=True)


def run_cli(video_path: str, ad_path: str, prompt: str):
    from agents.graph import run_pipeline
    print(f"\n🎬 SpotLight CLI")
    print(f"   Video  : {video_path}")
    print(f"   Ad     : {ad_path}")
    print(f"   Prompt : {prompt}\n")
    result = run_pipeline(video_path, ad_path, prompt)
    output = result.get("output_path")
    if output:
        print(f"\n✅ Done! Output saved → {output}")
    else:
        print(f"\n❌ Pipeline failed: {result.get('error', 'Unknown error')}")


def main():
    parser = argparse.ArgumentParser(description="SpotLight — AI Ad Insertion")
    parser.add_argument("--cli", action="store_true", help="Run in CLI mode")
    parser.add_argument("video",   nargs="?", help="Path to scene video (CLI mode)")
    parser.add_argument("ad",      nargs="?", help="Path to ad image/video (CLI mode)")
    parser.add_argument("prompt",  nargs="?", help="Placement prompt (CLI mode)")
    args = parser.parse_args()

    if args.cli:
        if not all([args.video, args.ad, args.prompt]):
            print("CLI mode requires: python main.py --cli video.mp4 ad.png 'prompt'")
            sys.exit(1)
        run_cli(args.video, args.ad, args.prompt)
    else:
        launch_ui()


if __name__ == "__main__":
    main()
