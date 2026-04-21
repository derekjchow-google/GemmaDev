#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "jax==0.10.0",
#     "gemma==3.3.0",
#     "kauldron==1.3.0",
#     "typeguard==4.4.1",
#     "tensorboard==2.18.0",
# ]
# ///

import pdb


import jax
import jax.numpy as jnp
from gemma import gm
import logging

import sys

print(f"jax version={jax.__version__}")

model = gm.nn.Gemma3_270M()
params = gm.ckpts.load_params(gm.ckpts.CheckpointPath.GEMMA3_270M_IT)

tokenizer = gm.text.Gemma3Tokenizer()
sampler = gm.text.Sampler(
    model=model,
    params=params,
    tokenizer=tokenizer,
)

print('Sampling')
out0 = sampler.sample("What is the capital of Canada?")
print('Done sampling')
print(out0)
