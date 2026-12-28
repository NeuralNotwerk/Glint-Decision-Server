# How this file was made

Everything is in `calib/decider/` of the [Glint Decision Server](https://github.com/NeuralNotwerk/Glint-Decision-Server) (commit `98ef8f6`). `gds` is its binary. Requests are
JSON lines: `{"id": ..., "purpose": ..., "request": {"state": ..., "questions": {...}}}` in the `/v1/systemone` form.
Python 3 with `decider-ai` 1.10.0 (and fastapi, which its server module imports), transformers 5, torch. The statistics, the solve, the float32 answers and the simulation ran on two Radeon AI PRO R9700 (gfx1201) through `calib/gpu.py`, which runs these same scripts unchanged: PyTorch 2.14.1+rocm7.2, Hessians and factorisations in float64. A run on a CPU gives codes that differ in about 0.7% of places (by at most 4 steps of 256) at the same error: measured on Strands Decider 2B, CPU build against GPU build. Without `calib/gpu.py` the scripts run on the CPU.

    export DQ_BUNDLE=<snapshot of the original>  DQ_NAME=decider-4b-mapika  DQ_WORK=<work folder>

    # 1. activation statistics of the float32 model (248 requests, 321,350 tokens: 1,723 s on two cards)
    python3 calib/gpu.py calib/decider/calibrate.py 20 calibration.jsonl

    # 2. activation steps and the GPTQ solve of every matrix (200 matrices: 389 s on one card); nothing is rounded
    python3 calib/gpu.py calib/decider/run.py build 20 8 8

    # 3. pack: configs.json is {"w8a8": {"default": [8, 8]}}
    python3 calib/decider/pack.py configs.json w8a8

    # 4. a golden request and the bit-exact check, at each level the backend has
    python3 calib/decider/run.py golden configs.json w8a8 heldout.jsonl <request id>
    gds check --family decider --model decider-4b-mapika-w8a8.d1q.safetensors --release <release folder> --golden golden.w8a8.safetensors \
        --backend cpu --backend-dir target/backends --level stages|blocks|graph

    # 5. answers on held-out requests against the float32 model, and the exact integer simulation on a sample of them
    python3 calib/gpu.py calib/decider/ref.py 20 heldout.jsonl heldout.fp32.jsonl
    gds check --family decider --model decider-4b-mapika-w8a8.d1q.safetensors --release <release folder> --requests heldout.jsonl \
        --expect heldout.fp32.jsonl --out heldout.gds.jsonl --backend <backend> --backend-dir target/backends
    python3 calib/gpu.py calib/decider/run.py evalq 20 sample.jsonl configs.json w8a8

    # 6. `score`, which our traffic does not have: 40 synthetic requests
    python3 calib/score_requests.py score.jsonl       # then as in 5

    # 7. the equalised build: choose the channel scales, then steps 2 to 5 again with DQ_EQ set and "w8a8e" for "w8a8" (593 s on one card)
    python3 calib/gpu.py calib/decider/run.py eq 20 8 $DQ_WORK/builds/eq.pt
    export DQ_EQ=$DQ_WORK/builds/eq.pt

## Which requests

A request whose state is over 4,000 characters keeps its first three questions. Tokens are counted by `gds tokens` in this
model's own layout; a request the model refuses is left out.

Calibration, from 504 real requests, up to 330,000 tokens: the shortest request of every (purpose, question type) pair and the two
longest requests under 16,000 tokens; then half of what is left of the budget shortest first, and the other half taken at even steps
from the requests in order of length. At most 60% of the requests are of the most common purpose while others are left.
Result: 248 requests, 711 questions, 321,350 tokens.

Held-out evaluation, from other real requests: nothing whose id or state occurs in any of the 504 calibration requests, chosen or
not; purposes take turns, each in the order of the SHA-256 of the request id; no request over 15,000 tokens; until 220,000 tokens.
Result: 82 requests, 251 answers, 219,829 tokens.

The requests come from real traffic and are private; the scripts rebuild everything from your own.

File: `decider-4b-mapika-w8a8.d1q.safetensors`, 4,851,924,384 bytes,
sha256 `a05fa81e798cd791e7ca744ebb5a62047454e16574bb817835aa380242f94e94`.

File: `decider-4b-mapika-w8a8e.d1q.safetensors`, 4,859,794,664 bytes,
sha256 `466b4fc38b5cae7352c98b44308102d544317e19e38a372db802352b1e618654`.
