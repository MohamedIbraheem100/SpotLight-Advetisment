"""
SpotLight — Model Registry
Handles lazy loading of all ML models with VRAM reporting.
"""
from __future__ import annotations
import gc
import torch
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
    AutoModelForZeroShotObjectDetection,
)
from diffusers import StableDiffusionInpaintPipeline

from config import (
    QWEN_MODEL_ID, GROUNDING_MODEL_ID, SD_MODEL_ID,
    OWL_MODEL_ID, SAM2_CONFIG, SAM2_CHECKPOINT,
    QWEN_DEVICE, SD_DEVICE, SAM2_DEVICE,
)


class ModelRegistry:
    """
    Central registry for all SpotLight models.
    Models are loaded lazily and cached after first load.
    """

    def __init__(self):
        self._qwen_model      = None
        self._qwen_processor  = None
        self._grounding_model = None
        self._grounding_proc  = None
        self._sd_pipe         = None
        self._owl_model       = None
        self._owl_processor   = None
        self._sam2_predictor  = None

    # ── Qwen 2.5 VL ───────────────────────────────────────────────
    @property
    def qwen(self) -> tuple:
        if self._qwen_model is None:
            print(f"⏳ Loading Qwen 2.5 VL 7B (4-bit) on {QWEN_DEVICE}...")
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            self._qwen_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                QWEN_MODEL_ID,
                quantization_config=bnb,
                device_map=QWEN_DEVICE,
            )
            self._qwen_processor = AutoProcessor.from_pretrained(QWEN_MODEL_ID)
            vram = torch.cuda.memory_allocated(0) / 1e9
            print(f"✅ Qwen loaded — VRAM: {vram:.1f}GB on {QWEN_DEVICE}")
        return self._qwen_model, self._qwen_processor

    # ── Grounding DINO ────────────────────────────────────────────
    @property
    def grounding(self) -> tuple:
        if self._grounding_model is None:
            print("⏳ Loading Grounding DINO on cuda:0...")
            self._grounding_proc = AutoProcessor.from_pretrained(GROUNDING_MODEL_ID)
            self._grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(
                GROUNDING_MODEL_ID,
                dtype=torch.float32,
            ).to("cuda:0")
            self._grounding_model.eval()
            print("✅ Grounding DINO loaded")
        return self._grounding_model, self._grounding_proc

    # ── Stable Diffusion Inpainting ───────────────────────────────
    @property
    def sd_pipe(self) -> StableDiffusionInpaintPipeline:
        if self._sd_pipe is None:
            print(f"⏳ Loading SD Inpainting on {SD_DEVICE}...")
            self._sd_pipe = StableDiffusionInpaintPipeline.from_pretrained(
                SD_MODEL_ID,
                torch_dtype=torch.float16,
                variant="fp16",
                safety_checker=None,
            ).to(SD_DEVICE)
            self._sd_pipe.enable_attention_slicing()
            print(f"✅ SD Inpainting loaded on {SD_DEVICE}")
        return self._sd_pipe

    # ── OWLv2 ─────────────────────────────────────────────────────
    @property
    def owl(self) -> tuple:
        if self._owl_model is None:
            from transformers import Owlv2Processor, Owlv2ForObjectDetection
            print("⏳ Loading OWLv2...")
            self._owl_processor = Owlv2Processor.from_pretrained(OWL_MODEL_ID)
            self._owl_model = Owlv2ForObjectDetection.from_pretrained(
                OWL_MODEL_ID,
                torch_dtype=torch.float32,
            ).to("cuda:0").eval()
            print("✅ OWLv2 loaded")
        return self._owl_model, self._owl_processor

    # ── SAM2 ──────────────────────────────────────────────────────
    @property
    def sam2(self):
        if self._sam2_predictor is None:
            from sam2.build_sam import build_sam2_video_predictor
            print(f"⏳ Loading SAM2 on {SAM2_DEVICE}...")
            self._sam2_predictor = build_sam2_video_predictor(
                SAM2_CONFIG,
                SAM2_CHECKPOINT,
                device=SAM2_DEVICE,
            )
            print(f"✅ SAM2 loaded on {SAM2_DEVICE}")
        return self._sam2_predictor

    def clear_cache(self):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


# Global singleton
registry = ModelRegistry()
