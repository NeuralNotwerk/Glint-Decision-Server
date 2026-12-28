# How this file was made

Everything is in `calib/nemotron/` of the [Glint Decision Server](https://github.com/NeuralNotwerk/Glint-Decision-Server) (commit `71dad8e`); `gds` is its binary. The calibration pass, the float32 reference, the solve and the exact simulation ran on an RTX 4090 (driver 610.57.04, PyTorch 2.11.0 with CUDA 13.0, transformers 5.23.0; layers in float32, sums and factorisations in float64), the rest on the CPU. Requests are JSON
lines: `{"id": ..., "request": {"state": ..., "questions": {...}}}` in the `/v1/systemone` form. The original ran under transformers 5.23.0.

    export DQ_BUNDLE=<snapshot of the original>  DQ_WORK=<work folder>  DQ_NAME=nemotron-3.5-decision-8b  DQ_STREAM=1  DQ_DEVICE=cuda    # DQ_DEVICE empty: the CPU

    # 1. activation statistics of the float32 model (157 requests, 381,891 tokens: 23 min on an RTX 4090)
    python calib/nemotron/calibrate.py 4 calibration.jsonl

    # 2. activation steps and the GPTQ solve of every matrix (238 matrices, 29 min on an RTX 4090); nothing is rounded
    python calib/nemotron/build.py 4 8 8

    # 3. pack; configs.json is {"w8a8": {"default": [8, 8]}}
    python calib/nemotron/pack.py configs.json w8a8

    # 4. a golden request and the bit-exact check, at each level the backend has
    python calib/nemotron/golden.py 4 configs.json w8a8 heldout.jsonl <request id>
    gds check --family nemotron --model nemotron-3.5-decision-8b-w8a8.d1q.safetensors --release <release folder> --golden golden.w8a8.safetensors \
        --backend cpu --backend-dir target/backends --level stages|blocks|graph

    # 5. held-out answers of the float32 model, of gds, and of the exact integer simulation on a sample
    python calib/nemotron/ref.py 4 heldout.jsonl heldout.fp32.jsonl
    gds check --family nemotron --model nemotron-3.5-decision-8b-w8a8.d1q.safetensors --release <release folder> --requests heldout.jsonl \
        --expect heldout.fp32.jsonl --out heldout.gds.jsonl --backend <backend> --backend-dir target/backends
    python calib/nemotron/evalq.py 4 sample.jsonl configs.json w8a8

## Which requests

A request whose state is over 4,000 characters keeps its first three questions. Tokens are counted by `gds tokens` in this model's own
layout; a request the model refuses is left out.

Calibration, from 504 real requests, up to 330,000 tokens: the shortest request of every (purpose, question type) pair and the two
longest requests under 16,000 tokens; then half of what is left of the budget shortest first, and the other half taken at even steps
from the requests in order of length. At most 60% of the requests are of the most common purpose while others are left.
Result: 157 requests, 458 questions, 381,891 tokens.

Held-out evaluation, from other real requests: nothing whose id or state occurs in any of the 504 calibration requests, chosen or not;
purposes take turns, each in the order of the SHA-256 of the request id; no request over 15,000 tokens; until 220,000 tokens.
Result: 58 requests, 172 answers, 159,866 tokens. The simulation's sample is taken from them in that order, only requests of at most 3,000 tokens (5,000 for pplx-decider-flash-v1.3), up to about 60 answers.

The requests come from real traffic and are private; the scripts rebuild everything from your own.

File: `nemotron-3.5-decision-8b-w8a8.d1q.safetensors`, 8,499,383,224 bytes,
sha256 `144daffe1d000095aa877d18061336c867f680e8c1c002b62e31114a39573b19`.
