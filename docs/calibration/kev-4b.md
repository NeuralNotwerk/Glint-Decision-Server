# How this file was made

Everything is in `calib/decider4b/` of the [Glint Decision Server](https://github.com/NeuralNotwerk/Glint-Decision-Server) (commit `6bf9652`). `gds` is its binary. Requests are
JSON lines: `{"id": ..., "purpose": ..., "request": {"state": ..., "questions": {...}}}` in the `/v1/systemone` form.
Python 3 with transformers 5.17.0, peft and torch as in kev's lock file; `DQ_RELEASE_CODE` is a checkout of [jaredpalmer/kev](https://github.com/jaredpalmer/kev). The statistics and the solve of `w8a8` ran on the CPU (EPYC 7532). The channel scales, the solve and the simulation of `w8a8e` ran on a Radeon AI PRO R9700 through `calib/gpu.py` (PyTorch 2.14.1+rocm7.2, factorisations in float64); the float32 reference on this GPU and on the CPU differ by at most 1.5e-5 in any answer.

    export DQ_BUNDLE=<snapshot of the original>  DQ_BASE=<snapshot of the base at the revision above>  DQ_RELEASE_CODE=<kev checkout>  DQ_NAME=kev-4b  DQ_WORK=<work folder>
    python3 calib/decider4b/kev_release.py <release folder for gds>

    # 1. activation statistics of the float32 model (250 requests, 328,240 tokens: 11,627 s on 20 CPU threads, 45 GB)
    python3 calib/decider4b/calibrate.py 20 calibration.jsonl

    # 2. activation steps and the GPTQ solve of every matrix (200 matrices: 2,395 s on 20 CPU threads); nothing is rounded
    python3 calib/decider4b/build.py 20 8 8

    # 3. pack: configs.json is {"w8a8": {"default": [8, 8]}}
    python3 calib/decider4b/pack.py configs.json w8a8

    # 4. a golden request and the bit-exact check, at each level the backend has
    python3 calib/decider4b/golden.py configs.json w8a8 heldout.jsonl <request id>
    gds check --family decider4b --model kev-4b-w8a8.d1q.safetensors --release <release folder> --golden golden.w8a8.safetensors \
        --backend cpu --backend-dir target/backends --level stages|blocks|graph

    # 5. answers on held-out requests against the float32 model, and the exact integer simulation on a sample of them
    python3 calib/decider4b/ref.py 20 heldout.jsonl heldout.fp32.jsonl
    gds check --family decider4b --model kev-4b-w8a8.d1q.safetensors --release <release folder> --requests heldout.jsonl \
        --expect heldout.fp32.jsonl --out heldout.gds.jsonl --backend <backend> --backend-dir target/backends
    python3 calib/decider4b/evalq.py 20 sample.jsonl configs.json w8a8

    # 6. `score`, which our traffic does not have: 40 synthetic requests
    python3 calib/score_requests.py score.jsonl       # then as in 5

    # 7. the equalised build: choose the channel scales, then steps 2 to 5 again with DQ_EQ set and "w8a8e" for "w8a8" (620 s on one card)
    python3 calib/gpu.py calib/decider4b/eq.py 20 8 $DQ_WORK/builds/eq.pt
    export DQ_EQ=$DQ_WORK/builds/eq.pt

## Which requests

A request whose state is over 4,000 characters keeps its first three questions. Tokens are counted by `gds tokens` in this
model's own layout; a request the model refuses is left out.

Calibration, from 504 real requests, up to 330,000 tokens: the shortest request of every (purpose, question type) pair and the two
longest requests under 16,000 tokens; then half of what is left of the budget shortest first, and the other half taken at even steps
from the requests in order of length. At most 60% of the requests are of the most common purpose while others are left.
Result: 250 requests, 724 questions, 328,240 tokens.

Held-out evaluation, from other real requests: nothing whose id or state occurs in any of the 504 calibration requests, chosen or
not; purposes take turns, each in the order of the SHA-256 of the request id; no request over 15,000 tokens; until 220,000 tokens.
Result: 86 requests, 261 answers, 219,834 tokens.

The requests come from real traffic and are private; the scripts rebuild everything from your own.

File: `kev-4b-w8a8.d1q.safetensors`, 4,865,039,616 bytes,
sha256 `2de7de64f3222d3258bb61bad40fb632aab9e81304b52159decbb93cb59239ad`.

File: `kev-4b-w8a8e.d1q.safetensors`, 4,865,039,816 bytes,
sha256 `0681be02e45fb44255610d830013f84f2832be6275db0e406fb83b55345940a9`.
