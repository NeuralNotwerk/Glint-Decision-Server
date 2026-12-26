# The `decider` family: Mapika/decider-2b, decider-4b, decider-0.8b

Decision models on the Qwen3.5 text trunk, read from the vocabulary logits
of the option letters. Weights and the release's code (`decider-ai` on PyPI,
1.10.0 was used) are Apache-2.0, as is the base (Qwen/Qwen3.5-2B-Base):
quantizing and redistributing are allowed with the notices kept. The model
card names training sets whose own terms are non-commercial or unstated
(IconQA, ScienceQA, TQA, RACE, RAVEN, VAST, ACOS, Hateful Memes); anybody
publishing a converted file should repeat that.

**The trunk is not this family's.** It is the one in
`src/family/decider4b/graph.rs` (`docs/decider4b.md` describes it), which
reads every size from the model's configuration. What is here is the prompt
(`src/family/decider/prompt.rs`), the read-out and its temperatures
(`mod.rs`), and in `calib/decider/` the request code and the container's
names.

| | 0.8B | 2B | 4B |
|---|---|---|---|
| Width, layers, feed-forward | 1024, 24, 3584 | 2048, 24, 6144 | 2560, 32, 9216 |
| Attention heads / key-value heads (256 each) | 8 / 2 | 8 / 2 | 16 / 4 |
| Gated delta net key / value heads (128 each) | 16 / 16 | 16 / 16 | 16 / 32 |
| Temperature: choice, noul, score | 1.03 for all | 2.465, 0.05, 2.833 | 2.098, 0.05, 3.152 |

Only the 2B has been run. The other two are read from their configurations.

## Request to tokens

Plain text, no chat template, no delimiter tokens:

    Context:
    <state>

    Question: <instructions>
    Options:
    (A) <option>
    (B) <option>
    Answer: (

- Every question is a row of its own: context, then question. The labels are
  A to Z, then the 229 two-letter strings that are one token (255 in all).
  Up to ten options the question is tokenized as one string; from eleven on
  it is assembled from tokens, one label token an option.
- A `score` is judged level by level (`isolated_levels`): one yes/no row a
  level, which shows neither the level's number nor the other levels.
- A context over 32,768 tokens is cut there without notice, as in the
  release. Its other limits (1,024 rows, 36,864 tokens a row, 1,048,576 over
  the rows) refuse. `gds --max-tokens` is 32,768 by default and refuses
  earlier, so a full-length context needs a larger value.

Deliberate differences from the release's server:

- a refusal is HTTP 400 with an `error` object (there 422, 413 or 500);
- refused here and served there: `independent: false`, pictures (`assets`,
  `image`, `media`), an empty `questions`, options that are lists or
  objects inside a list, `NaN` as a level key or JSON literal;
- a `score` answer is the median level (there the expected value); numbers
  are not rounded to four decimals; `confidence` is the largest probability
  (there it is rescaled, and `certainty`, `level_fit` and `fit_mass` are
  added);
- only `/v1/systemone`: no `/decide` route. A release whose configuration
  asks for the chat layout, `schema_first` or `temperature_by_options` is
  refused at load.

## The read-out

With `h` the final-normed hidden state at the row's last token and `E` the
token embedding (the release ties its head to it):

    logit[j] = h . E[label j],   p = softmax(logit / T)

`T` depends on the answer's type. A score's distribution is P(yes) of each
level's row, normalised.

The release's 0.05 for `noul` was picked for a benchmark's band rule, not
fitted: it multiplies the logit difference by 20, so nearly every yes/no
answer is 0 or 1 and says nothing of the model's certainty. The release's
own note gives 3.185 as the calibrated value. `gds` serves what
`decider_config.json` says. It also means that any small change near a tie,
quantization included, moves a `noul` answer far; compare builds at the
calibrated temperature, or on logits, as well as on the served answers.

## One pass per request

As decider4b: a branched sequence, the context once and every row continuing
from its end, or one causal row each on a backend without branches
(`GLINT_DECIDER_ROWS=1` forces that). On the CPU backend the two are
bit-identical.

## ABI

No function, operation or feature bit was added, and no kernel changed. The
family needs what decider4b needs (feature level 2) without the pointer head,
plus `glint_head` or `glint_graph_create` / `glint_graph_run` of level 1.
One thing the header leaves unsaid: `glint_graph_run` is here given level 2
blocks and `(state_len, group)` of a branched causal sequence. The CPU backend
does this (tested); CUDA and Vulkan do by reading their code, unproven on a
card. SYCL and HIP have no whole-forward level and serve at blocks.

The 2B and 0.8B have one value head per key head in the gated delta net,
where decider4b has two. `tests/backend_conformance.rs` has that shape too
now (`gated_delta_net_with_one_value_head_per_key_head`); it has run on the
CPU backend only.

## Conversion

`calib/decider/`, CPU, the release's own request code around HF transformers.
`dq.py` loads decider4b's and replaces the request and the read-out; `run.py`
runs decider4b's `build`, `eq`, `golden`, `evalq`, `ablate` and `selftest` on
this model; `calibrate.py`, `pack.py`, `ref.py`, `tokens_ref.py`, `tricky.py`
and `tiny.py` are this family's. `ref.py --release` also compares with the
release's own `system_one`.

    DQ_BUNDLE=<snapshot> DQ_WORK=<work folder> python calib/decider/calibrate.py THREADS requests.jsonl
    ... run.py build THREADS 8 8 ; pack.py configs.json w8a8 ; run.py golden configs.json w8a8 requests.jsonl ID

Then `run.py eq` and `DQ_EQ=<work folder>/builds/eq.pt` for the equalised
build. The 2B has 156 integer matrices over 96 GEMM inputs.

Tokenizer: transformers 5, which `decider-ai` requires, gives every
`Qwen2Tokenizer` its own split pattern, without `\p{M}`, and ignores the one
in `tokenizer.json`. The two differ on combining marks (Hindi, Thai, ...).
The 2B's file already has the library's pattern; `gds` sets it whatever the
file says, so a sibling whose file differs still matches the release.

## Checked so far

All on the CPU backend. The request files are not in the repository.

- Tokens: identical to the release's on 126 synthetic corner cases (47 of
  them refused by both), 14 generic edge cases and 708 real requests
  (725,989 tokens).
- The float reference against the release's own `system_one`: 36 answers of
  the real 2B, largest difference 4.7e-5 (the release rounds to 1e-4).
- The trunk read from the vocabulary, synthetic container
  (`tests/decider4b_graph.rs`): stages, blocks and whole forward, branched
  and one row a question, bit for bit.
- A smoke build of the real 2B (`w8a8`, GPTQ on only 12 short invented
  requests, so **not a file to serve or judge**): 156 of 156 integer sums
  exact at each of the three levels; 36 answers on those same 12 requests at
  mean 0.0023, largest 0.016 from the float model, no decision changed.

## Not done yet

- Calibration on a real set, and any accuracy figure on requests the
  calibration has not seen. `w8a8e` was only built for the random small model.
- `answer_holds` is decider4b's, not measured for this family.
- No run on any GPU backend.
- The 4B and 0.8B: neither loaded nor their tokens checked.
- Which `noul` temperature a published file should carry.
- Pictures, `independent: false`, the chat and schema-first layouts.
