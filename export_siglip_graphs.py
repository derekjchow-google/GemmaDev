#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "jax[cpu]",
#     "numpy",
#     "safetensors",
# ]
# ///
import sys

import jax
import jax.numpy as jnp
import numpy as np
from safetensors.flax import load_file

from siglip2_jax import (
    HIDDEN,
    IMAGE_SIZE,
    NUM_PATCHES,
    PATCH,
    feedforward,
    mha_subblock,
    patchify_stem_nhwc,
    post_layernorm,
    single_head_attention,
    transformer_block,
    transformer_tower,
    unflatten_params,
)

DEFAULT_PARAMS = "siglip2_vision_params.safetensors"

def export_function(fn, abstract_args):
    """JIT-lower a function with abstract inputs and write StableHLO text."""
    lowered = jax.jit(fn).lower(*abstract_args)
    hlo_text = lowered.as_text()
    return hlo_text


def export_feedforward(block_params):
    hidden_inputs = jax.ShapeDtypeStruct((NUM_PATCHES, HIDDEN), jnp.bfloat16)
    @jax.jit
    def feedforward_baked(x):
        return feedforward(x,
            block_params["ln2_w"], block_params["ln2_b"],
            block_params["fc1_w"], block_params["fc1_b"],
            block_params["fc2_w"], block_params["fc2_b"]
        )
    return export_function(feedforward_baked, (hidden_inputs,))


def export_mha(block_params):
    hidden_inputs = jax.ShapeDtypeStruct((NUM_PATCHES, HIDDEN), jnp.bfloat16)
    @jax.jit
    def mha_baked(x):
        return mha_subblock(x,
            block_params["ln1_w"], block_params["ln1_b"],
            block_params["q_w"], block_params["q_b"],
            block_params["k_w"], block_params["k_b"],
            block_params["v_w"], block_params["v_b"],
            block_params["o_w"], block_params["o_b"])
    return export_function(mha_baked, (hidden_inputs,))


def export_block_subgraph(block_params):
    hidden_inputs = jax.ShapeDtypeStruct((NUM_PATCHES, HIDDEN), jnp.bfloat16)
    @jax.jit
    def block_baked(x):
        return transformer_block(x, block_params)
    return export_function(block_baked, (hidden_inputs,))


def export_transfomer_tower(block_params):
    hidden_inputs = jax.ShapeDtypeStruct((NUM_PATCHES, HIDDEN), jnp.bfloat16)
    @jax.jit
    def transfomer_tower_baked(x):
        return transformer_tower(x, block_params)
    return export_function(transfomer_tower_baked, (hidden_inputs,))


def export_patchify_stem(patch_w, patch_b, pos_emb):
    network_inputs = jax.ShapeDtypeStruct((IMAGE_SIZE, IMAGE_SIZE, 3),
                                          jnp.bfloat16)
    kernel = patch_w.transpose(0, 2, 3, 1)  # [O, I, H, W] -> [O, H, W, I]
    @jax.jit
    def patchify_stem_baked(x):
        return patchify_stem_nhwc(x, kernel, patch_b, pos_emb)
    return export_function(patchify_stem_baked, (network_inputs,))


def main():
    flat = load_file(DEFAULT_PARAMS)
    vparams = unflatten_params(flat, dtype=jnp.bfloat16)

    patchify_stem_text = export_patchify_stem(
        vparams["patch_w"], vparams["patch_b"], vparams["pos_emb"])
    open("patchify_stem.stablehlo.mlir", "w").write(patchify_stem_text)

    for i, block_params in enumerate(vparams["blocks"]):
        mha_subgraph_text = export_mha(block_params)
        open(f"mha_subgraph_{i}.stablehlo.mlir", "w").write(mha_subgraph_text)

        feedforward_subgraph_text = export_feedforward(block_params)
        open(f"feedforward_subgraph_{i}.stablehlo.mlir", "w").write(
            feedforward_subgraph_text)

    block_subgraph_text = export_block_subgraph(vparams["blocks"][0])
    open("block_subgraph.stablehlo.mlir", "w").write(block_subgraph_text)

    transformer_tower_subgraph_text = export_transfomer_tower(vparams["blocks"])
    open("transformer_tower_subgraph.stablehlo.mlir", "w").write(
        transformer_tower_subgraph_text)


if __name__ == "__main__":
    main()
