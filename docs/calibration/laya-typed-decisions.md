# How this file was made

Everything is in `calib/laya/` of the [Glint Decision Server](https://github.com/NeuralNotwerk/Glint-Decision-Server) (commit `60f0f9d`); `gds` is its binary. CPU only. Requests are JSON
lines: `{"id": ..., "request": {"state": ..., "questions": {...}}}` in the `/v1/systemone` form. The original ran under transformers 5.7.0 and torch 2.11.0.

    export LQ_BUNDLE=<snapshot of the original>  LQ_CODE=<snapshot of convaiinnovations/laya, whose package reads it>  LQ_REPO=convaiinnovations/laya-typed-decisions  LQ_WORK=<work folder>  LQ_NAME=laya-typed-decisions

    # 1. activation statistics of the float32 model (237 requests, 329,554 tokens: 26 min on 12 threads)
    python3 calib/laya/calibrate.py 12 calibration.jsonl

    # 2. activation steps and the GPTQ solve of every matrix (120 matrices, 5 min on 12 threads); nothing is rounded
    python3 calib/laya/build.py 12 8 8

    # 3. pack; configs.json is {"w8a8": {"default": [8, 8]}}
    python3 calib/laya/pack.py configs.json w8a8

    # 4. a golden request and the bit-exact check, at each level the backend has
    python3 calib/laya/golden.py configs.json w8a8 heldout.jsonl <request id>
    gds check --family laya --model laya-typed-decisions-w8a8.d1q.safetensors --release <release folder> --golden golden.w8a8.safetensors \
        --backend cpu --backend-dir target/backends --level stages|blocks|graph

    # 5. held-out answers of the float32 model, of gds, and of the exact integer simulation on a sample
    python3 calib/laya/ref.py 12 heldout.jsonl heldout.fp32.jsonl
    gds check --family laya --model laya-typed-decisions-w8a8.d1q.safetensors --release <release folder> --requests heldout.jsonl \
        --expect heldout.fp32.jsonl --out heldout.gds.jsonl --backend <backend> --backend-dir target/backends
    python3 calib/laya/evalq.py 12 sample.jsonl configs.json w8a8

## Which requests

A request whose state is over 4,000 characters keeps its first three questions. Tokens are counted by `gds tokens` in this model's own
layout; a request the model refuses is left out.

Calibration, from 504 real requests, up to 330,000 tokens: the shortest request of every (purpose, question type) pair and the two
longest requests under 16,000 tokens; then half of what is left of the budget shortest first, and the other half taken at even steps
from the requests in order of length. At most 60% of the requests are of the most common purpose while others are left.
Result: 237 requests, 792 questions, 329,554 tokens.

Held-out evaluation, from other real requests: nothing whose id or state occurs in any of the 504 calibration requests, chosen or not;
purposes take turns, each in the order of the SHA-256 of the request id; no request over 15,000 tokens; until 220,000 tokens.
Result: 103 requests, 317 answers, 219,797 tokens. The simulation's sample is the first of them, in that order, up to about 130 answers.

The requests come from real traffic and are private; the scripts rebuild everything from your own.

File: `laya-typed-decisions-w8a8.d1q.safetensors`, 586,198,060 bytes,
sha256 `fd2580087b95251ca25bfe98612cb1d6bc66438af8be6c61bb478b92575569d6`.
