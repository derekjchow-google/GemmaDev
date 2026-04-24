#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "jax[cpu]",
#     "torch",
#     "transformers>=4.49",
#     "safetensors",
# ]
# ///
"""
Export SigLIP2 vision encoder parameters to a safetensors file.

Loads the model via transformers, extracts vision encoder weights into
JAX arrays (bfloat16), flattens the nested param dict, and writes them
to a safetensors file.
"""

import sys

import jax.numpy as jnp
import torch
from safetensors.flax import save_file
from transformers import AutoModel

from siglip2_jax import extract_vision_params

MODEL_ID = "google/siglip2-base-patch32-256"
DEFAULT_OUTPUT = "siglip2_vision_params.safetensors"


def flatten_params(params, prefix=""):
    """Flatten nested param dict into {dotted.key: jax array} pairs."""
    flat = {}
    for k, v in params.items():
        full_key = f"{prefix}{k}" if prefix else k
        if k == "blocks":
            for i, blk in enumerate(v):
                flat.update(flatten_params(blk, prefix=f"blocks.{i}."))
        elif isinstance(v, dict):
            flat.update(flatten_params(v, prefix=f"{full_key}."))
        else:
            flat[full_key] = v
    return flat


def main():
    output_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUTPUT

    print(f"Loading {MODEL_ID} via transformers …")
    model = AutoModel.from_pretrained(MODEL_ID, dtype=torch.float32)
    model.eval()

    print("Extracting vision encoder parameters (bf16) …")
    state = model.state_dict()
    vparams = extract_vision_params(state, dtype=jnp.bfloat16)

    print("Flattening parameters …")
    flat = flatten_params(vparams)

    print(f"Writing {len(flat)} tensors to {output_path} …")
    save_file(flat, output_path)

    total = sum(a.size for a in flat.values())
    print(f"Done — {total:,} parameters saved.")


if __name__ == "__main__":
    main()
