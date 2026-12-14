"""Text-to-image generation with the LoRA fine-tuned Stable Diffusion 1.5 (notebook 04).

The generator reads the prompts of a reference ImageSet (one record per SDT frame and modality) and writes a
generated ImageSet with the same records in the same order, so every generated image can be matched to the
SDT frame whose label it was asked to reproduce.
"""
import numpy as np
import torch
from tqdm.auto import tqdm

from . import config as C
from .export import ImageSet, ImageSetWriter


def _dtype(dev):
    return torch.float16 if str(dev).startswith(("cuda", "mps")) else torch.float32


def load_pipeline(lora_dir=None, base=C.BASE_MODEL, dev="cuda", lora_scale=1.0):
    """SD 1.5 pipeline, optionally with the trained LoRA (lora_dir=None gives the zero-shot baseline)."""
    from diffusers import StableDiffusionPipeline
    pipe = StableDiffusionPipeline.from_pretrained(base, torch_dtype=_dtype(dev), safety_checker=None,
                                                   requires_safety_checker=False)
    if lora_dir is not None:
        pipe.load_lora_weights(str(lora_dir))
        if lora_scale != 1.0:
            pipe.fuse_lora(lora_scale=lora_scale)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(dev)


def generate_set(pipe, reference: ImageSet, out_dir, model_name, seed=C.SEED, steps=30, guidance=5.0,
                 batch_size=8, limit=None, negative_prompt=None):
    """One generated image per reference record (same prompt, modality, requested pose, source).

    Each image uses its own seed (seed + record index), so runs are reproducible and two models get the same
    starting noise for the same record.
    """
    recs = reference.records[:limit] if limit else reference.records
    with ImageSetWriter(out_dir) as w:
        for start in tqdm(range(0, len(recs), batch_size), desc=model_name):
            batch = recs[start:start + batch_size]
            gens = [torch.Generator(device="cpu").manual_seed(seed + start + j) for j in range(len(batch))]
            images = pipe(prompt=[r["text"] for r in batch],
                          negative_prompt=[negative_prompt] * len(batch) if negative_prompt else None,
                          num_inference_steps=steps, guidance_scale=guidance, generator=gens,
                          height=C.CANVAS, width=C.CANVAS).images
            for j, (r, img) in enumerate(zip(batch, images)):
                # store as single-channel code (the model was trained on gray images; channel mean)
                code = np.asarray(img).astype(np.float32).mean(axis=2).round().astype(np.uint8)
                w.add(code, modality=r["modality"], pose=r["pose"], box=None, text=r["text"],
                      source=r["source"], model=model_name, seed=seed + start + j, steps=steps, guidance=guidance)
    return ImageSet(out_dir)
