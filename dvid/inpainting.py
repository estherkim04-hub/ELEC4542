"""Pretrained diffusion inpainting and exact selective compositing (Member 2).

Production deliberately fails without a GPU rather than silently returning fake
pixels. Tests inject a deterministic lightweight backend; that backend must not
be used to support experimental quality claims.
"""
import os
import numpy as np
from PIL import Image
from .contracts import H, W, check_mask, check_rgb

DEFAULT_MODEL = "stable-diffusion-v1-5/stable-diffusion-inpainting"
DEFAULT_PROMPT = (
    "Photorealistic real-world scene, preserve original architecture and materials, "
    "consistent perspective and lighting, natural textures, no new objects"
)
_PIPE = None
_PIPE_MODEL = None
_BACKEND = None


def set_inpainting_backend(fn):
    """Inject a callable for tests only; None restores genuine diffusion."""
    global _BACKEND
    _BACKEND = fn


def load_model(model_id=None):
    """Load and cache a pretrained inpainting pipeline on a CUDA accelerator."""
    global _PIPE, _PIPE_MODEL
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for real diffusion; no fake fallback is allowed")
    model_id = model_id or os.getenv("DVID_INPAINT_MODEL", DEFAULT_MODEL)
    if _PIPE is None or model_id != _PIPE_MODEL:
        from diffusers import StableDiffusionInpaintPipeline, StableDiffusionXLInpaintPipeline
        cls = StableDiffusionXLInpaintPipeline if "sdxl" in model_id.lower() else StableDiffusionInpaintPipeline
        # The SD safety checker replaces "flagged" outputs with an all-black image.
        # It fires on ordinary interiors (false positives) and a black fill then
        # poisons the metrics and, under reuse, every later frame. Disabled for
        # this research pipeline; set DVID_SAFETY_CHECKER=1 to keep it.
        kw = {} if os.getenv("DVID_SAFETY_CHECKER", "0") == "1" else \
            {"safety_checker": None, "requires_safety_checker": False}
        if "sdxl" in model_id.lower():
            kw = {}  # SDXL inpainting ships without a safety checker
        _PIPE = cls.from_pretrained(model_id, torch_dtype=torch.float16, **kw)
        # Offload saves memory on small (Colab) GPUs but is slow; on a cluster
        # GPU with >= 12 GB set DVID_CPU_OFFLOAD=0 to keep the model on the GPU.
        if os.getenv("DVID_CPU_OFFLOAD", "1") == "1":
            _PIPE.enable_model_cpu_offload()
        else:
            _PIPE = _PIPE.to("cuda")
        _PIPE.set_progress_bar_config(disable=True)
        _PIPE_MODEL = model_id
    return _PIPE


def inpaint(warped_rgb, hole_mask, seed=0):
    """Return raw FULL model output (B); never composite outside the mask here."""
    check_rgb(warped_rgb, "warped_rgb")
    check_mask(hole_mask, "hole_mask")
    if not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer")
    if _BACKEND is not None:
        raw = _BACKEND(warped_rgb, hole_mask, int(seed))
    elif not hole_mask.any():
        raw = warped_rgb.copy()
    else:
        import torch
        pipe = load_model()
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        with torch.inference_mode():
            result = pipe(
                prompt=os.getenv("DVID_PROMPT", DEFAULT_PROMPT),
                negative_prompt=os.getenv("DVID_NEGATIVE_PROMPT", "duplicate objects, distortions, blurry, watermark"),
                image=Image.fromarray(warped_rgb),
                mask_image=Image.fromarray((hole_mask.astype(np.uint8) * 255)),
                width=W, height=H,
                num_inference_steps=int(os.getenv("DVID_STEPS", "25")),
                guidance_scale=float(os.getenv("DVID_GUIDANCE", "7.5")),
                generator=generator,
            ).images[0]
        raw = np.asarray(result.convert("RGB"), dtype=np.uint8)
        if raw[hole_mask].max() <= 2:
            import warnings
            warnings.warn("inpainting returned a black hole fill (safety checker?)", RuntimeWarning)
    check_rgb(raw, "raw_inpainted_rgb")
    return raw


def selective_composite(warped_rgb, raw_inpainted_rgb, hole_mask):
    """For C/D, preserve every valid warped pixel bit-for-bit."""
    check_rgb(warped_rgb, "warped_rgb")
    check_rgb(raw_inpainted_rgb, "raw_inpainted_rgb")
    check_mask(hole_mask, "hole_mask")
    completed = warped_rgb.copy()
    completed[hole_mask] = raw_inpainted_rgb[hole_mask]
    check_rgb(completed, "completed_rgb")
    return completed
