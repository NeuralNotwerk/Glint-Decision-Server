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
| `mixB` | 4-bit x 4-bit on the matrices that tolerate it, 8-bit elsewhere | passes for `d1` (32 of 142 matrices: feed-forward and convolution of the last layers); a few percent faster overall | CPU, SYCL, HIP, CUDA. Not Vulkan |
| `mixA` | 4-bit on more matrices | fails accuracy for `d1` on every backend | as `mixB` |
| `w4a4` | 4-bit x 4-bit everywhere | fails accuracy for `d1`; needs training with the quantizer in the loop, which is not built | as `mixB` |
| E4M3 (`fp8`) | 8-bit float weights, float activations | calibrated and measured for `d1`: slightly less accurate than `w8a8` and 3 to 8 times slower. Not servable | a Vulkan test kernel only |
| 4-bit float | | not built. Native only on hardware none of the measured cards are | none |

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

Accept it on the evaluation set against float32 (mean, 99th percentile, largest difference,
decisions changed, production decisions changed) before making any other type.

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
- Choose which inputs to narrow by measuring each one's cost alone, then combine the cheapest.
  Judge every combination on the whole evaluation set; the errors add up faster than the
  per-input figures suggest.
- The kernel being exact says nothing about the build. Check both: every product against a CPU
  sum (the backend's kernel test), and the answers against the build's own simulation.
- Expect a small whole-request gain. The 4-bit multiply runs at about twice the rate, but only
  the narrowed matrices benefit and the rest of the request is unchanged.

## E4M3 (8-bit float weights)

    build_fp8.py THREADS [NAME_REGEX]      # GPTQ onto scale[row] * E4M3
    eval_fp8.py ...                        # answers over the evaluation set

Serving it needs additions that do not exist yet: a float weight upload and a float GEMM in the
ABI, a feature bit, and `weight_kind` in the manifest, then a kernel per backend. Raise that
before starting; do not add provisional exports to a served library.

## Recording a build

For every build attempted, passed or failed: the configuration, the calibration set's size, the
evaluation figures against float32 and against the simulation, and the verdict. A failed build
stays in the record so it is not tried again blind.

Model files, statistics and request files stay outside the repository.
