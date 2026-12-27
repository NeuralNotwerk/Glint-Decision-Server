# The request sets behind the Qwen3.5 builds

How the calibration and held-out requests of the 8-bit builds of `strands`, `decider`, `intern`, `kev` and `h2o`
were chosen. The requests come from real traffic and are private; the rule is written so that anybody can apply it to
their own. 504 requests were there to calibrate on and 639 others to evaluate on.

Both sets: a request whose state is over 4,000 characters keeps its first three questions. Tokens are counted by
`gds tokens` in the model's own layout. A request the model refuses is left out.

**Calibration**, up to 330,000 tokens, in this order:

1. the shortest request of every (purpose, question type) pair;
2. the two longest requests under 16,000 tokens;
3. half of what is left of the budget, shortest first;
4. the other half, taken at even steps from the requests in order of length.

At most 60% of the requests are of the most common purpose while others are left.

**Held-out evaluation**, up to 220,000 tokens: nothing whose id or state occurs in any of the 504 calibration
requests, chosen or not. Purposes take turns, each in the order of the SHA-256 of the request id. No request over 15,000
tokens (`h2o`: 6,000, because it reads the state once a question and needs enough answers).

| | Calibration: requests / questions / tokens | Held out: requests / questions / tokens |
|---|---|---|
| strands | 416 / 1,594 / 329,059 | 199 / 699 / 219,907 |
| decider | 248 / 711 / 321,350 | 82 / 251 / 219,829 |
| intern | 226 / 639 / 253,769 | 87 / 264 / 219,943 |
| kev | 250 / 724 / 328,240 | 86 / 261 / 219,834 |
| h2o | 115 / 293 / 329,385 (first reads) | 78 / 292 / 219,641 (first reads) |

Neither set has a `score` question. `calib/score_requests.py` writes 40 invented requests with 120 of them, reported
apart.
