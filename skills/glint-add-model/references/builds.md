# Converting a model to each build type

Every build is a `d1q` container (`<name>.d1q.safetensors`): packed weight codes, one scale per
weight row, Hadamard rotation signs, one activation step per GEMM input, the remaining float
tensors, and a manifest naming the `family`, the `arch` and the build. **Every code is solved by
GPTQ against calibration statistics. Nothing is rounded, for any purpose.**

All conversion runs on CPU. `calib/` holds the first family's scripts and `calib/<family>/` each
later one's; a new family copies the layout. Check free memory and bound the threads before a
calibration pass.

## The types

| Build | Weights x activations | State | Runs on |
|---|---|---|---|
| `w8a8` | 8-bit x 8-bit integer everywhere | the baseline; accepted for both families | every backend |
| `w8a8e` | the same, after channel equalisation | accepted for `decider4b` (drift down a third) | every backend (same format) |
| `int4-late` | 4-bit x 4-bit on the matrices that tolerate it, 8-bit elsewhere | passes for `d1` (32 of 142 matrices: feed-forward and convolution of the last layers); a few percent faster overall | every backend but Metal |
| `int4` | 4-bit on more matrices | outside limits for `d1` on every backend | as `int4-late` |
| `int4-all` | 4-bit x 4-bit everywhere | outside limits for `d1` (mean 0.077, 8% changed); published with its figures | as `int4-late` |
| `w4a8` | 4-bit weights under 8-bit activations | packed on the card; half the weight memory of `w8a8` | every backend |
| `fp8`, `mxfp8`, `mxfp4`, `nvfp4` | small-float weights with E4M3 activations (`nvfp4`: with NVFP4 activations): one format, by element grid and block scale | solver, container and kernels exist; see the listing for which builds exist and pass | `docs/builds-matrix.md` |

`docs/builds-matrix.md` is the listing of every build on every backend. It is written by
`scripts/builds_matrix.py` from `docs/results/<model>.json`: add a run there, never to a table.

**Every format of a release is built, and every calibrated file is staged and published**, one `.safetensors` file per format in
the model's one repository. A build outside the accuracy limits says so with its figures ("outside limits: mean ..., ... %
changed"), in the card and in the matrix, and a better mix goes beside it. What is never published: an uncalibrated file, or one
whose products a backend gets wrong. Before staging, search the card, the recipe and the file's manifest for the path of the machine that
made it (`calib/no_local_path.py` takes one out of a packed file; no tensor byte changes). One script does them all from the kept statistics, and can be stopped and started again:

    calib/every_format.py FAMILY settings.json [BUILD ...]

**On a card.** `DQ_DEVICE=xpu` or `cuda` sends the solve of every format there (needs native float64). Two checks come first:

1. For every new PyTorch build, before anything else: `calib/batch_check.py xpu|cuda`. It must report no wrong matrix. PyTorch 2.14.1
   for ROCm silently returned wrong products when one batched product held more than 65,536 matrices.
2. For every kind of card: solve one model that already has CPU solves, compare codes and scales matrix by matrix, and judge both
   files. laya on the Arc cards: every integer code and scale the same; FP8 differs in at most 0.005% of a matrix's codes.

Judge with `every_format.py`'s `card` setting. A float build also keeps one CPU run as the reference.

`gds` can be given several `--model` files; it serves the one whose pairs the device lists first.
A backend lists (8,8) before (4,4) unless told otherwise, so the 8-bit build stays preferred.

## Common first steps (once per model)

    calibrate.py            # one pass of the calibration requests:
                            # per GEMM input, the Hessian of the rotated activations and sample rows
    ref.py                  # float32 answers for the evaluation set (the truth)

## `w8a8`

    build.py THREADS 8 8            # per input the activation step; per matrix GPTQ
    pack.py ...                     # the container; reads it back against the solved codes
    golden.py ...                   # one request: inputs, codes, exact int32 sums
    evalq.py ...                    # exact integer simulation over the evaluation set

Judge it on the evaluation set against float32 (mean, 99th percentile, largest difference,
decisions changed, and changed among the decisions that are acted on) before making any other type.

## `w8a8e` (channel equalisation)

For a model whose 8-bit drift is dominated by accumulated activation noise. Per GEMM input, a
per-channel factor is folded into the tensors on both sides of it, so the format, the ABI and
the kernels do not change.

    eq.py                           # choose the factors on the calibration rows
    DQ_EQ=<factors> build.py THREADS 8 8     # re-solve every matrix on the transformed statistics
    pack.py, golden.py, evalq.py    # as above, under the new build name

First confirm the cause with `ablate.py` (leave chosen inputs' activations or weights float and
measure). Equalisation does nothing for a weight problem.

## Mixed and full 4-bit

    build.py THREADS 4 4 [NAME_REGEX]      # solve the chosen matrices at 4 bits
    pack.py CONFIGS.json <name>            # the configuration names which matrices take which pair

- 4-bit codes are two's-complement nibbles, element 2i in the low nibble of byte i, rows padded
  to a whole byte.
- A 4-bit matrix needs 4-bit activations on its input, so a whole GEMM input moves together.
- Choose which inputs to narrow by measuring each one's cost alone (`calib/widths.py ... alone`), then combine the cheapest
  (`calib/curve.py`; no solve or pack for each mix). Choose on the calibration set, then judge the choice once on the evaluation set.
  Without the per-input measurement, judge two orders: `late` (from the last layer backwards) and `late-1` (the same with the
  last layer itself kept wide). On some models the last layer alone does most of the damage: decider-0.8b in int4 changed 29 of
  251 answers with 7% of the work narrow in the first order and 3 in the second, the count of the all-int8 build.
  Judge every combination on the whole evaluation set; the errors add up faster than the
  per-input figures suggest.
- The kernel being exact says nothing about the build. Check both: every product against a CPU
  sum (the backend's kernel test), and the answers against the build's own simulation.
- Expect a small whole-request gain. The 4-bit multiply runs at about twice the rate, but only
  the narrowed matrices benefit and the rest of the request is unchanged.

## Small floats: `fp8`, `mxfp8`, `mxfp4`, `nvfp4`, and mixes

NVFP4 is native on NVIDIA Blackwell only. On every card here it is decoded, or its kernel is not written: never list it as native. Try laya first:
its `fp8` changed 25 of 545 decisions and its `mxfp4` 55, where `w8a8` changed 11 (`docs/laya.md`).

Every family's `build.py` takes a format's name in place of the weight bits, and `e4m3` for the activations. The statistics
are the ones kept from `calibrate.py`, so nothing is calibrated twice:

    build.py THREADS fp8 e4m3 [NAME_REGEX]     # also mxfp8, mxfp4
    build.py THREADS nvfp4 nvfp4 [NAME_REGEX]  # NVIDIA's NVFP4: both sides, as its hardware needs
    pack.py CONFIGS.json <name>                # {"fp8": {"default": ["fp8", "e4m3"]},
                                               #  "mxfp4-fp8": {"default": ["fp8", "e4m3"], "overrides": [["ffn_mid", ["mxfp4", "e4m3"]]]}}
    golden.py, evalq.py                        # as for integers

- `calib/formats.py` holds the one solver. A format is an element grid (E4M3, E5M2, E2M1) and a scale layout (none, a power of
  two per 32, an E4M3 number per 16), over one float32 a row. Codes come out of GPTQ. A block's scale is chosen when the
  loop reaches the block, by the same Hessian-weighted error, on the weights as corrected so far.
- There is no rotation, so the Hessian is turned back (`unrotate`) from the kept statistics.
- E4M3 activations carry a relative error of about 2.5% whatever the value's size, some ten times the noise power of rotated int8.
  Expect `fp8` to sit behind `w8a8` in accuracy at the same file size.
- One GEMM input has one activation type. An integer and a float weight cannot share an input.
- The golden file holds outputs, not integer sums, for float products: see `testing.md`.

## Recording a build

For every build, inside the limits or not: the configuration, the calibration set's size, the
evaluation figures against float32 and against the simulation, and the verdict, in
`docs/results/<model>.json`. A build outside the limits is published all the same, with its figures in
the card and in the matrix (`SKILL.md`, "Acceptance").

Model files, statistics and request files stay outside the repository.
