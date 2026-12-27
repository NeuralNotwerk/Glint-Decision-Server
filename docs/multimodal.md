# Media inputs: pictures and video

What the multimodal releases accept, how `gds` takes media, and which model
reads what. **The next section is the state of every model.** Sections 1 to 11
are the design and the results of the first family done this way, `d1`
(LiquidAI d1-2B, an LFM3-VL model); the request contract, decoding, limits and
endpoints in them hold for every family.

## Which model reads what

Every family whose release has a vision tower serves pictures when it is given
the tower's file (`--vision`, made by `calib/vision_pack.py`). Without it, or
for a model that has no tower, a request with media is refused by name: HTTP
400, never ignored.

| Family | Release | Pictures | Video | Tower, and where it comes from | Where media stand in the prompt |
|---|---|---|---|---|---|
| `d1` | LiquidAI/d1-2B, d1-Omni-2B | yes | yes | LFM3-VL's convolution and attention tower, in the release | head of the user turn, in list order |
| `lfm2` | LiquidAI/d1-3B | yes, any number | no | SigLIP2 (27 layers, 1152 wide) and a 2 x 2 projector, in the release | head of the user turn: tiles by row and column, then a thumbnail |
| `d3` | vllm-sr/d3-mini, -nano, -lite, -edge; grafanalabs/gavel-1-nano | yes, any number | yes, 2 frames a second | Qwen3.5, in the release | pictures, then videos, before the state |
| `pplx` | perplexity-ai/pplx-decider-flash v1.2, v1.3 and relatives | yes; 1,638,400 pixels each | no | Qwen3.5, in the release | before the state |
| `intern` | internlm/Intern-Decision-4B | 1 to 8; 16,777,216 pixels each, 8,192 tokens in all | no | Qwen3.5, in the release | `Picture N: ` and the picture, before the text |
| `h2o` | h2oai/h2o-lightning-4b | up to 8; 1,638,400 pixels, 3,276,800 when an unsure answer is read again | no | Qwen3.5, in the release | before the state; its own temperatures |
| `sensenova` | sensenova/SenseNova-Decision-4B | yes; 1,638,400 pixels each | one a request, as frames | Qwen3.5, trained, in the release, with four heads for boxes and time spans | named by a question, or `<image:N>` in the text |
| `decider` | Mapika/decider-2b | up to 4; 768 x 768 pixels each | no | Qwen3.5-2B-Base's, in the release's `vision/` | in front of the whole prompt; the state may name one (`assets`) |
| `strands` | StrandsAgents/strands-decider-2B-hobson-v21 | up to 4; longer side 448 | no | Qwen3.5-2B-Base's: **not in the release**, which names the base revision | before the state's text, a line each |
| `decider4b` | roudone/Decider-4B, jaredpalmer/kev-4b | no | no | the releases are text models | |
| `nemotron` | nvidia/NVIDIA-Nemotron-3.5-Decision-8B | no | no | none | |
| `laya` | convaiinnovations/laya | no | no | none | |

They fall into three groups by what had to be written:

1. **The Qwen3.5 tower** (`src/family/qwen35/tower.rs`, `media.rs`): seven
   families, one tower, one processor (`src/family/vision.rs`), one packer.
   24 layers of 1024 at patches of 16, global attention with the row and the
   column of a patch each turning half of every head, a learned 48 x 48
   position table resized to the picture, and a projector that joins 2 x 2
   patches. A family sets its pixel bounds, how a picture is opened (EXIF,
   transparency) and resized (torch, Pillow, SenseNova's own sizing), and its
   place in the prompt. The trunk gives a picture token three positions (time,
   row, column); the text after it goes on from the largest.
2. **SigLIP2** (`src/family/lfm2/tower.rs`, `picture.rs`): d1-3B. No positions
   in the attention; the learned 16 x 16 table is resized with antialiasing. A
   picture over 524,288 pixels is cut into 2 to 10 tiles of 512 x 512 and shown
   once more whole. The trunk takes picture tokens as it takes text.
3. **LFM3-VL** (`src/family/d1/tower.rs`): the rest of this document.

Two towers that look the same are not always the same: d3-mini, Intern and h2o
carry identical weights; pplx v1.3, SenseNova and the two bases each differ, so
an exchanged file would load and give wrong answers. A vision file therefore
says which release it is for, and `gds` refuses it for another.

**What pictures do to the calibrated files: nothing.** The language model's
8-bit file is the one made from text; the tower beside it is float, the
release's own weights byte for byte. Whether text-only calibration holds for
picture tokens is measured per model below.

### How it is proven

`calib/qwen35_media_ref.py` and `calib/lfm2/media_ref.py` run each release's own
request code; `gds media` compares tokens, picture sizes and every pixel value,
`gds tower` the tower's output with HF transformers' in float32. The set is 55
requests: 1 x 1 to 4000 x 3000 pixels, sides 200 to 1 and beyond, grey, 16-bit,
palette, transparent, EXIF-turned, JPEG, several pictures, video as frames;
beside it each release's own request forms.

| Family | Tokens and pixels against the release's processor | Tower against the float model: worst relative error (held to 1e-3) |
|---|---|---|
| `d3` | 55 requests, 109.4 M values, 0 differ | 3.5e-5 |
| `pplx` | 55, 91.6 M, 0 differ | 2.7e-5 |
| `intern` | 55, 84.4 M, 0 differ | 2.7e-5 |
| `h2o` | 73 (assets and other forms with them), 166.8 M in the main set, 0 differ | 4.5e-5 |
| `sensenova` | 83 (28 of its own forms), 152 M, 0 differ | 2.6e-5 |
| `decider` | 63 (8 with `assets`), 60.4 M in the main set, 0 differ | 6.5e-5 |
| `strands` | 55, 29.6 M, 0 differ | 5.0e-5 |
| `lfm2` | 55, 43.6 M, 0 differ | 4.4e-6 |

**Whole path, small random models** made in the release's layout
(`calib/<family>/tiny.py`), `gds`'s 8-bit file against the release's code in
float32, 114 answers over 38 pictures, the same at stages, blocks and whole
forward: `pplx` mean 0.0047, largest 0.017; `intern` 0.0046, 0.012; `h2o`
0.0059, 0.032; no decision changed. The answers move with the picture as the
release's do (correlation 0.99, 0.88, 0.97; with the pictures shuffled 99% of
trials are under 0.40). That proves order and placement, not a real model's
accuracy.

**Real models**, the calibrated 8-bit files on the CPU backend against each
release's own code in float32 (`calib/qwen35_media_answers.py`,
`calib/lfm2/media_answers.py`, then `gds check`): 23 requests, 117 answers (48
`noul`, 46 `choice`, 23 `score`), on a photograph of parcels and variants of it,
test pictures, two and three pictures, and one text request.

| Family | Mean difference | 99th percentile | Largest | Decisions changed | The same file on text (CPU) |
|---|---|---|---|---|---|
| `decider` | 0.0039; `choice` alone 0.0060 | 0.026 | 0.030 | 0 | 0.0059, yes/no at temperature 3.185 |
| `strands` | 0.0038 | 0.013 | 0.013 | 0 | 0.0050 |
| `sensenova` | 0.0043 | 0.026 | 0.033 | 1 | 0.0101 |
| `d3`, **a smoke build** | 0.0041 | 0.023 | 0.028 | 0 | not measured |
| `lfm2` | 0.0042 | 0.023 | 0.031 | 0 | 0.0062 |
| `intern` | 0.0088 | 0.035 | 0.077 | **3** | 8 of 264 decisions changed |
| `d1` | section 9 | | | | |

So text-only calibration holds on these pictures for `decider`, `strands`,
`sensenova` and `lfm2`: none is clearly further from its float model than it is
on text. **`intern` fails its limit on changed decisions (2.6% against 1.5%), as
it does on text (3.0%)**; its three changes are near ties of the float model
(margins under 0.03). Three limits of this check. The pictures are few and easy,
and a sure answer moves little. decider's 48 `noul` answers all read 0 or 1 at the
temperature it ships with (0.05), so they show only that no decision changed;
its `choice` figure is the one to compare. And `pplx`, `h2o` and `d3`
had no calibrated file of the real model when this was measured: for them it is
not known. d3's row is a file solved from 7 short requests (`docs/d3.md`); it
shows that pictures go through the real model rightly, not what a calibrated
file will give.

Video, 3 requests of 9 answers, too few to judge: `sensenova` mean 0.0020,
largest 0.008; `d3` 0.0035, 0.014. SenseNova's boxes and time spans, 30: where
the model's own confidence is 0.5 or more (11) an edge moves 0.012 of the side
or the length at most, 0.003 on average; below that (19) 0.020 on average and
0.14 at most.

### Boxes and time spans

- d1: `box` and `boxes`, read from the vocabulary (section 6).
- SenseNova: `box` in its structured form, `bbox` and `temporal_grounding` in
  its native form. Each is a pair of small float heads over the hidden states,
  run on the host; their weights are part of the vision file.
  (`docs/sensenova.md`)
- h2o: its `box` is written out by guided generation, which `gds` does not do:
  refused.
- pplx: its `locate` adapter takes no pictures and is not served.

### Differences from the releases

- PNG and JPEG only. SenseNova's, strands' and h2o's servers also open WebP,
  and some GIF.
- No URL is fetched, though h2o's server would.
- SenseNova takes video files; `gds` takes that model's video as frames with
  times or a rate, because the release's own reading of a file is not
  reproduced. A request over its 262,144 tokens is refused where the release
  samples the video again more coarsely.
- decider's processor asks for at most 768 x 768 pixels by an argument that
  transformers before 5.27 ignores, so the release's own answers depend on that
  version. `gds` keeps the documented bound.
- A picture that is taken by the release but larger than `gds`'s own limits
  (16 MiB, 40 M pixels; both can be raised) is refused.
- With pictures in a request, text that spells out the model's placeholder
  token is refused.

### On the cards

Two operations were added for these towers and trunks, at the end of the ABI:
`GLINT_OP_GELU_TANH` and `GLINT_OP_ATTENTION_AXES` (`glint_gelu_tanh`,
`glint_attention_prepare_axes`: positions given per axis, for the trunk's
picture tokens). Every backend has them. On Metal they pass the conformance test
(`kernels/metal/README.md`); no picture has been through a model there. The
trunk's attention layers are driven stage by stage in a request with pictures,
the other layers as blocks.

Run on 2026-12-27 on an Arc Pro B70, a Radeon AI PRO R9700 and an RTX 4090.
Conformance passes on all six pairs of backend and card, and the golden
requests of nine calibrated files stay bit-exact at every level each backend
has. Every tower is held to 1e-3 of the float model's features:

| Tower, worst relative error | `decider` | `strands` | `sensenova` | `lfm2` | `d3` | `pplx` | `intern` | `h2o` |
|---|---|---|---|---|---|---|---|---|
| SYCL, Arc Pro B70 | 9.7e-5 | 6.6e-5 | 2.2e-5 | 4.2e-6 | 3.6e-5 | 3.6e-5 | 3.6e-5 | 4.2e-5 |
| Vulkan, Arc Pro B70 | 1.2e-4 | 1.3e-4 | 5.5e-5 | 1.2e-5 | 3.3e-5 | 3.2e-5 | 3.2e-5 | 2.8e-5 |
| HIP, Radeon R9700 | 1.5e-4 | 1.8e-4 | 5.1e-5 | 1.1e-5 | 3.8e-5 | 3.3e-5 | 3.3e-5 | 2.8e-5 |
| Vulkan, Radeon R9700 | 8.9e-5 | 1.4e-4 | 5.1e-5 | 1.1e-5 | 3.9e-5 | 3.2e-5 | 3.2e-5 | 3.1e-5 |
| CUDA, RTX 4090 | 1.1e-4 | 1.6e-4 | 4.6e-5 | 1.1e-5 | 3.1e-5 | 2.9e-5 | 2.9e-5 | 3.1e-5 |
| Vulkan, RTX 4090 | 7.8e-5 | 1.2e-4 | 5.3e-5 | 1.2e-5 | 3.0e-5 | 3.0e-5 | 3.0e-5 | 3.0e-5 |

The calibrated 8-bit files against each release in float32, the same requests as
on the CPU above:

| 117 answers: mean / 99th percentile / largest / changed | `decider` | `strands` | `sensenova` | `lfm2` | `d3`, the smoke build |
|---|---|---|---|---|---|
| SYCL, Arc Pro B70 | 0.0036 / 0.027 / 0.032 / 0 | 0.0039 / 0.017 / 0.017 / 0 | 0.0049 / 0.035 / 0.054 / 1 | 0.0046 / 0.023 / 0.055 / 1 | 0.0038 / 0.017 / 0.025 / 2 |
| Vulkan, Arc Pro B70 | 0.0034 / 0.024 / 0.032 / 0 | 0.0040 / 0.013 / 0.014 / 0 | 0.0041 / 0.030 / 0.030 / 1 | 0.0044 / 0.021 / 0.024 / 0 | 0.0042 / 0.020 / 0.024 / 1 |
| HIP, Radeon R9700 | 0.0040 / 0.028 / 0.036 / 0 | 0.0041 / 0.016 / 0.018 / 0 | 0.0055 / 0.037 / 0.039 / 1 | 0.0043 / 0.018 / 0.045 / 0 | 0.0042 / 0.028 / 0.039 / 0 |
| Vulkan, Radeon R9700 | 0.0040 / 0.036 / 0.037 / 0 | 0.0042 / 0.016 / 0.025 / 0 | 0.0060 / 0.041 / 0.084 / 2 | 0.0040 / 0.022 / 0.023 / 0 | 0.0045 / 0.020 / 0.022 / 1 |
| CUDA, RTX 4090 | 0.0040 / 0.037 / 0.039 / 0 | 0.0040 / 0.014 / 0.015 / 0 | 0.0055 / 0.033 / 0.047 / 1 | 0.0050 / 0.041 / 0.052 / 1 | 0.0041 / 0.023 / 0.026 / 0 |
| Vulkan, RTX 4090 | 0.0036 / 0.030 / 0.037 / 0 | 0.0041 / 0.015 / 0.032 / 0 | 0.0052 / 0.036 / 0.038 / 1 | 0.0042 / 0.026 / 0.054 / 0 | 0.0043 / 0.024 / 0.037 / 1 |

Every run is inside its family's limits. No card is clearly further from the
float model than the CPU is, and Intel, AMD and NVIDIA do not differ. The
decisions that change in this table are close calls of the float model: its two
best options are within 0.11 of each other in each. SenseNova's video (9 answers) is at mean
0.0010 to 0.0028, largest 0.011, d3's at 0.0024 to 0.0047, 0.019; no decision
changed. SenseNova's boxes and time spans: with a confidence of 0.5 or more an
edge moves 0.009 of the side or length at most; below that 0.034 on average on
the worst card, and once 0.31, where the model's own confidence is 0.1.

| mean / 99th percentile / largest / changed | d1-2B, 352 answers | d1-2B, 171 boxes and estimates | d1-Omni-2B, 352 | d1-Omni-2B, 171 |
|---|---|---|---|---|
| SYCL, Arc Pro B70 | 0.0045 / 0.022 / 0.027 / 2 | 0.0030 / 0.021 / 0.032 / 1 | 0.0053 / 0.026 / 0.039 / 2 | 0.0037 / 0.032 / 0.059 / 1 |
| Vulkan, Arc Pro B70 | 0.0045 / 0.022 / 0.043 / 2 | 0.0032 / 0.029 / 0.031 / 2 | 0.0050 / 0.024 / 0.035 / 2 | 0.0039 / 0.034 / 0.042 / 1 |
| HIP, Radeon R9700 | 0.0040 / 0.024 / 0.035 / 1 | 0.0029 / 0.024 / 0.027 / 2 | 0.0046 / 0.026 / 0.031 / 1 | 0.0038 / 0.032 / 0.043 / 2 |
| Vulkan, Radeon R9700 | 0.0047 / 0.023 / 0.035 / 3 | 0.0031 / 0.027 / 0.035 / 1 | 0.0053 / 0.024 / 0.036 / 0 | 0.0037 / 0.034 / 0.034 / 2 |
| CUDA, RTX 4090 | 0.0045 / 0.024 / 0.054 / 1 | 0.0028 / 0.017 / 0.020 / 2 | 0.0050 / 0.022 / 0.025 / 3 | 0.0034 / 0.023 / 0.044 / 3 |
| Vulkan, RTX 4090 | 0.0046 / 0.021 / 0.045 / 1 | 0.0029 / 0.032 / 0.032 / 3 | 0.0046 / 0.022 / 0.028 / 0 | 0.0038 / 0.038 / 0.043 / 1 |

`pplx`, `intern` and `h2o` ran with the small random models only: 114 answers
over 38 pictures, `pplx` mean 0.0040 to 0.0054, largest 0.022; `intern` mean
0.0034 to 0.0038, largest 0.011; `h2o` mean 0.0031 to 0.0062, largest 0.042; no
decision changed. On a second set of 33 answers, some with several pictures,
`pplx` changed one or two near ties on some cards.

**SYCL refused d1-3B's tower at first**: SigLIP2's heads are 72 values wide and
the kernel took 16, 32, 64 and 128. It takes 72 since commit `6272d67`.

To run a card again (`$B` the backend):

    cargo test --release --test backend_conformance     (GLINT_TEST_BACKEND set to the backend's library)
    gds tower --family F --release R --vision V --backend $B --requests small.jsonl --expect F.small.feat.safetensors
    gds check --model M --release R --vision V --backend $B --requests answers.jsonl --expect F.answers.float.jsonl

## 1. Survey

### 1.1 Inputs

| | d1-2B (`api.py`, `media.py`, `runner.py`) | SenseNova-Decision-4B (`serve_sensenova_decision.py`, `sensenova_decision/media.py`) |
|---|---|---|
| Kinds | pictures, video; audio only on the Omni checkpoints (d1-2B has no feature extractor and refuses it) | pictures, video |
| Where in a request | `media`: a list, in order; each item a picture or `{"type": "image" \| "video" \| "audio", "path" \| <type>: value}` | `images`: a list; `videos`: a list; a question names its item by index (`"image": 0`, `"video": 0`) |
| A picture is | a decoded image (Python object) or a local path | a `data:image/...;base64,` URL, a `{"data_base64"}` / `{"base64"}` / `{"part"}` object (multipart upload), or a path under the server's media folder (`.jpg .jpeg .png .webp`) |
| A video is | its frames (decoded images) with their `fps`, or a path the processor decodes | a data URL / multipart file (`.mp4 .mov .webm .mkv`, decoded with PyAV), or `{"frames": [...], "timestamps": [...], "duration": s}` |
| Remote URLs | not handled by the release (its README example fetches one in the caller's code) | refused (`Remote media URLs are not supported`); Hugging Face URLs only in the client-side helper |
| Where media sit in the prompt | at the head of the user turn, before the state, in list order; `state` may be `null` when the media are the whole state | per its own template (not surveyed further here: that family's port owns it) |
| Several pictures | yes, any number; a `box` / `boxes` question needs exactly one | yes; a `bbox` question names one by index |
| Picture size rule | capped at `d1_vision_max_pixels` (1,638,400) by a bicubic downscale, then resized to multiples of 32 with at least 65,536 pixels; aspect ratio over 200 refused | 1,638,400 pixels at most (`image_max_pixels`), aspect ratio over 200 refused |
| Video rule | frames sampled at 2 per second of the clip (4 to 768 frames), resized together to multiples of 32 under a budget for the whole clip, paired in time (2 frames a patch), each pair written as `<T seconds>` and its tokens | up to 8,192 frames and 3,600 s, 131,072 pixels a frame, 245,760 visual tokens |

### 1.2 Question types that need media

| | d1 | SenseNova |
|---|---|---|
| Any type over a picture or a video | `noul`, `choice`, `score` and the typed reads all take media in the state | the same for its types |
| Only with a picture | `box` (one object: presence and four edges), `boxes` (every instance, up to `max`) | `bbox` |
| Only with a video | none | `temporal_grounding` |

d1 reads a box at five answer slots in one pass: a yes/no presence, then one
distribution over the numbers 0 to 999 (thousandths of the picture) for each
of top, bottom, left and right. `boxes` repeats that block `max` times (16
by default), block k being present when there are at least k instances.
Both are vocabulary reads at marked positions, the machinery `noul` and
`score` already use, several slots a question.

Types that do not need media:

- multiple choice (`"multiple": true`) and the estimate (`"type": "number"`
  with a `range`) are slot reads like a box: marked slots, yes/no or a
  number grid, a calibration table. They share the box machinery, so they
  were added with it (section 6).
- `text`, `number` and `date` without a range are pointer reads: the slot's
  hidden state against the hidden state of every state position, a span
  search, then number and date parsing (`pointer.py`, `parsing.py`,
  `json_spans.py`). That is a second read-out (the final hidden state of
  every state row through the release's pointer head, character offsets of
  every token, about 500 lines of parsing rules), not shared with the box.
  Not cheap; not done. gds refuses them with HTTP 400 naming what it serves.

### 1.3 Endpoints

| Endpoint | d1 release | SenseNova server | gds before this work |
|---|---|---|---|
| `POST /v1/systemone` | (Python `system_one`; the llama.cpp server gives this route) | yes, also as `/v1/decisions`, and `/v1/decide` (legacy shape) | yes |
| Several requests in one call | `system_one_batch` | no | no |
| Token count of a request | `tokens(state, questions)` | no | no |
| `GET /health` | (llama.cpp) | yes, 503 when the worker is down | yes (`/health`, `/healthz`) |
| `GET /v1/models` | (llama.cpp) | yes | yes |
| What the server accepts (limits, types) | none | `GET /docs`: an OpenAPI document | no |
| Media upload without base64 | none | `multipart/form-data`: a `request` field and one part a file | no |
| Per-call options | `score_readout`, `abstain_below`, `set_size` | answer profiles (`raw`, `decisive`) by model name | none |

Worth serving in gds, and added (section 8): media on `/v1/systemone`; a
batch route; a token-count route; a capabilities route, because a caller has
to know whether this instance takes pictures and what its limits are before
it sends megabytes. Not added: multipart upload (it needs a multipart parser
crate for a third of the bytes; the JSON body limit covers the largest
picture the models read), the OpenAPI document, per-call read-out options
and SenseNova's route aliases and profiles (they belong with that family).

## 2. The request contract

One contract for every family. A family says which kinds it takes; the
core refuses the rest with HTTP 400.

    POST /v1/systemone
    {
      "state": "A shelf in the store room." | {...} | null,
      "media": [
        "data:image/png;base64,iVBORw0...",
        {"type": "image", "data": "data:image/jpeg;base64,/9j/4AAQ..."},
        {"type": "image", "data": "<bare base64>"},
        {"type": "image", "path": "shelf/cam3.png"},
        {"type": "video", "fps": 30, "frames": ["data:image/png;base64,...", ...]}
      ],
      "questions": {
        "damaged": {"type": "noul", "instructions": "Is any box damaged?"},
        "red_one": {"type": "box", "instructions": "The red box."},
        "all": {"type": "boxes", "instructions": "Every box.", "max": 4}
      }
    }

- `media` is d1's own name and order. `images` and `videos` (SenseNova's
  names) are accepted as the same list: the items of `images`, then those of
  `videos`. A request gives `media` or the pair, not both.
- A picture is inline: a `data:image/<format>;base64,` URL, or
  `{"type": "image", "data": ...}` holding a data URL or bare base64
  (`data_base64` and `base64` are read as `data`; an OpenAI-style
  `{"type": "image_url", "image_url": {"url": "data:..."}}` too).
  Formats: PNG and JPEG, told by the bytes, not by the label.
- An audio clip (d1-Omni-2B) is `{"type": "audio", "data": ...}` in `media`,
  a data URL, OpenAI's `input_audio`, or an item of `audios`; WAV, or with
  `--ffmpeg` a compressed file. A question's `instructions` may be one too.
  `docs/d1-omni.md` has the forms and formats.
- **No remote fetch.** Any `http:`, `https:`, `file:` or other URL scheme is
  refused with HTTP 400. gds never opens a connection on a caller's word:
  a decision server sits inside the network its callers want to reach.
- **Local files only by option.** `{"path": ...}` is refused unless the
  server was started with `--media-dir <folder>`. Then the path must be
  relative, is resolved (links followed) and must still lie under that
  folder and be a regular file; anything else is HTTP 400 with one message
  that does not say whether the file exists.
- A video is its frames, in order, with the clip's frame rate `fps` (d1) or
  `timestamps` and `duration` (SenseNova; parsed, refused by d1 with what to
  send instead). Each frame is a picture as above. The model samples the
  frames it reads from those given (d1: 2 a second of the clip).
- A video may also be a **file**, only when the server was started with
  `--ffmpeg <program>`: `{"type": "video", "data": "data:video/mp4;base64,..."}`
  (or bare base64; a bare string in `videos` too) or `{"type": "video",
  "path": "clips/belt.mp4"}` under `--media-dir`. MP4 / MOV and WebM /
  Matroska, told by the first bytes; H.264, HEVC, VP8, VP9, AV1 and MPEG-4
  video. gds reads the file's frame count and rate, picks the frames the
  model samples, and has only those decoded, in a separate process
  (section 3.6). Without `--ffmpeg` a video file is refused with HTTP 400
  saying to send frames. An item gives exactly one of `frames`, `data`,
  `path`.
- Limits, all HTTP 400 with an `error` object (`invalid_request_error`),
  set by server options:

  | Option | Default | Bounds |
  |---|---|---|
  | `--max-media` | 8 | media items a request (a video counts once) |
  | `--max-frames` | 64 | frames of one video |
  | `--max-media-bytes` | 16 MiB | one picture's encoded bytes |
  | `--max-image-pixels` | 40,000,000 | one picture's decoded width x height (checked from the header, before decoding) |
  | `--max-tokens` | 32,768 | the whole sequence, picture tokens included (`exceed_context_size_error`, as for text) |
  | `--max-video-bytes` | 32 MiB | one video file |
  | `--max-video-seconds` | 300 | one video file's length, as its container states it |
  | `--max-audio-bytes` | 32 MiB | one audio clip |
  | `--max-audio-seconds` | 300 | one audio clip's length |
  | `--video-timeout` | 60 s | one run of the decoder, for video or audio, before it is killed |

  `--max-frames` bounds a video file too: the frames the model samples from
  it (d1: 2 a second, so 32 seconds at the default). `--max-image-pixels`
  bounds a video frame.

  plus the family's own rules (d1: aspect ratio at most 200; a `box` or
  `boxes` question with exactly one picture). The HTTP body limit stays
  64 MiB.

The answer shapes are the release's (`api.answer`, `box.py`):

    "red_one": {"type": "box", "box": {"top": 0.212, "bottom": 0.538, "left": 0.1, "right": 0.42},
                "found": 0.97, "confidence": 0.81}
    "all": {"type": "boxes", "boxes": [{"box": {...}, "found": 0.99, "confidence": 0.8}, ...],
            "count": 2, "at_least": false, "presence": [0.99, 0.93, 0.04, 0.01]}

Edges are fractions of the picture: 0 the top or left side, 1 the bottom or
right. `box` is `null` and `confidence` 0 when `found` is under 0.5.
`presence[k]` is the probability of at least k + 1 instances; `at_least` is
true when every block read is present (there may be more: raise `max`, 16
at most).

The two typed questions that need no media:

    "topics": {"type": "choice", "multiple": true, "instructions": "Which topics does it touch?",
               "criteria": {"billing": "Charges and refunds", "shipping": "Delivery"}}
      -> {"type": "choice", "choices": ["shipping"], "probabilities": {"billing": 0.2, "shipping": 0.95}}
    "stars": {"type": "number", "instructions": "How many stars?", "range": [1, 5], "step": 1, "unit": "stars"}
      -> {"type": "number", "number": 4.0, "interval": [3.0, 5.0], "unit": "stars"}

`interval` is the central 80 percent, read at the levels the release's
calibration table gives. A range without `step` is read on 128 values.

## 3. Design

### 3.1 Where each step runs

| Step | Where | Notes |
|---|---|---|
| Contract: `media` parsing, sources, limits | host core, `src/media/` | shared by every family |
| Decoding PNG and JPEG to 8-bit RGB | host core, `src/media/decode.rs` | crates `png` and `zune-jpeg` |
| Resampling | host core, `src/media/resample.rs` | the two resamplers the releases use, reproduced (section 4) |
| The family's processor: size rule, patches, normalisation, placeholder tokens | host, `src/family/vision.rs` | token for token and pixel for pixel the release's |
| Vision tower and projector | device backend, float, driven by the host at the stage level | new ABI feature level 3 (section 3.3) |
| Language model | device backend, integer, unchanged | picture features replace the embedding rows of the placeholder tokens |
| Read-out: several slots a question, box answers | host, `src/family/d1/`, `src/readout.rs` | |

Decoding and resampling are on the host because they are byte-exact integer
work on small data, differ by release and not by device, and must not depend
on a card. Nothing of it is in a backend.

**Crates.** Two decoders, both pure Rust, both built from the cargo
registry, nothing vendored. The repository is Apache-2.0; every licence
below is compatible with it (permissive, no copyleft).

| Crate | Version | Licence | What it is | Use and upkeep | Tests |
|---|---|---|---|---|---|
| `png` | 0.18.1 | MIT OR Apache-2.0 | the image-rs project's PNG codec (`image-rs/image-png`) | the PNG decoder of the `image` crate, the standard Rust imaging library | its repository holds the PngSuite conformance files and fuzz targets (\*) |
| `zune-jpeg` | 0.5.19 | MIT OR Apache-2.0 OR Zlib | the JPEG decoder of the zune-image project | the JPEG decoder the `image` crate depends on since 0.25 (its `Cargo.toml` in the local registry names it) | fuzz targets and comparison against libjpeg-turbo in its repository (\*); here: 7 files decoded bit for bit as libjpeg-turbo does (section 4) |
| `zune-core` | 0.5.6 | MIT OR Apache-2.0 OR Zlib | options and byte readers of `zune-jpeg` | comes with it | |
| `fdeflate`, `flate2`, `miniz_oxide`, `crc32fast` | | MIT OR Apache-2.0 (and Zlib for miniz_oxide) | inflate and CRC for `png` | `flate2` is the rust-lang project's own | |

(\*) From the projects' repositories as known, not checked from this
machine: the published crates carry no test folders, and the local registry
holds no download counts. What was checked here: the licence files inside
each crate, that `image` 0.25.10 depends on both, and the pixel equality
of section 4.

`zune-jpeg` was kept over the older `jpeg-decoder` (the `image` crate's
decoder before 0.25): `image` moved to `zune-jpeg`, it is the maintained
one, and it reproduced libjpeg-turbo's output exactly on the test files
(same integer inverse transform and the same "fancy" chroma upsampling),
which a decoder with another transform would not. It is run with its safe
options, a size check from the header before any pixel is decoded, and a
panic in either decoder is caught and becomes an HTTP 400.

The `image` crate itself was not taken: it brings colour management and a
dozen formats this server must not parse from untrusted callers. Base64 is
decoded by forty lines in `src/media/`.

### 3.2 The model file

The vision tower and projector are float tensors copied from the release in
their own precision (bfloat16): 14 layers of width 1,024 and the projector,
about 190 M values, 0.4 GB. Nothing is quantized, so nothing is rounded.

They are an optional **vision section** of a `d1q` container:

- tensors named `vision.<the release's own name>`;
- `"vision"` in the manifest: `{"format": "d1q-vision-1", "source": <the
  release and revision>, "dtype": ["BF16"], "tensors": 138, "values":
  189380352, "quantized": "nothing: ..."}`. The architecture is already in
  `arch` (`vision_config`, the projector fields, the token ids).

A file without the section is what it always was and serves text. Because
the section is the same for every build of a model (w8a8, mixB), it may also
be a file of its own, given with `--vision <file>`: a safetensors file
holding only the section. The published text-only files therefore stay as
they are, and one vision file serves all of them. `calib/vision_pack.py`
writes either form (`--into <model file>` for a copy of a model file with
the section inside) and reads its output back against the release, byte
for byte. Both forms were loaded and served; giving both at once is an
error at startup.

A server without a vision section refuses media with HTTP 400 saying so.

### 3.3 What the vision path needs from the ABI: feature level 3

The d1 tower (`modeling_lfm3_vl.py`) per frame of `h x w` patches, rows in
merge-block order (the 2 x 2 blocks the projector merges are consecutive):

    x = rmsnorm(linear(pixels, patchifier), embedding_norm)
    per layer (pre-norm, no output norm):
      conv layer:       n = rmsnorm(x, operator_norm)
                        x += linear(conv2d_gate(linear(n, in_proj)), out_proj)
      attention layer:  n = rmsnorm(x, operator_norm)
                        qkv = linear(n, [q; k; v]); RMS-norm q and k per head; 2-D rotary
                        x += linear(attention(qkv, every patch of the frame), out_proj)
      both:             x += linear(swiglu(linear(rmsnorm(x, ffn_norm), [w1; w3])), w2)
    features = linear_bias(gelu(linear_bias(merge_rows(layernorm(x), 4), l1)), l2)

Frames are independent of each other in every operation, so the host runs
the tower one frame at a time (a picture is one frame; a video is one frame
per pair of sampled frames). That keeps every operation's shape simple and
the attention all-to-all within its call.

Already in the ABI and used as they are: `glint_rmsnorm`, `glint_linear`,
`glint_swiglu`, `glint_attention` (with `GLINT_MASK_SET` and `state_len` =
rows: every row sees every row), `glint_add`, `glint_linear_bias`,
`glint_buffer_write` (the pixel patches, host to device).

Added at feature level 3, all float, each with a `GLINT_OP_*` bit, specified
in `kernels/glint_backend.h`, implemented in `kernels/cpu` and held to plain
arithmetic in `tests/backend_conformance.rs`:

| Operation | What it computes |
|---|---|
| `glint_conv2d_gate` | the gated depthwise K x K convolution over one frame's patch grid, zero padded, rows in merge-block order |
| `glint_attention_prepare_axial` | RMS-norm of each Q and K head, then the rotary embedding with the row angle on the first half of the pairs and the column angle on the second |
| `glint_layernorm` | mean and variance normalisation with weight and bias |
| `glint_gelu` | the exact (erf) GELU |
| `glint_merge_rows` | `n` consecutive rows concatenated into one |
| `glint_scatter` | `dst[rows[r]] = src[r]`: the features into the language model's embedding rows |
| `glint_graph_run_features` (flag `GLINT_FEATURE_GRAPH_FEATURES`) | the whole forward with some embedding rows replaced by given features |

A library without these is used exactly as before: it loads, serves text,
and `gds` refuses media on it naming the missing operation. At the block
level the host scatters into the hidden state between `glint_embed` and the
first block; at the whole-forward level it uses `glint_graph_run_features`
when the backend has it and otherwise drops to the block level for requests
with media.

### 3.4 What stays float

Everything on the vision path: the tower and projector weights (bf16 as
released), every vision activation, and the features handed to the language
model. The language model is the integer build unchanged: its quantizers
take their step from each row's own RMS, so a row holding a picture feature
is quantized like any other row. Whether its calibration, which saw text
only, holds on picture rows was measured, not assumed: it does (section 5).

### 3.5 The read-out

A question may have several answer positions. A prepared sequence carries,
per question, every position (`Sequence.slots`), and the request, per
question and position, the tokens scored there (`Prepared.slot_readouts`; a
box's four edges share one table of 1,000 number tokens). `noul`, `choice`,
`score` and an estimate have one position, as before. A box has five: the
release writes `present:`, `top:`, `bottom:`, `left:`, `right:` on lines
after the assistant header and reads at each colon's token
(`prompt.marked_suffix`); `boxes` has five a block (`present k:` ...), a
multiple choice one an option (its name as JSON). One forward pass scores
the union of the tokens at every position.

Typed positions are read raw (temperature 1) and their probabilities go
through the release's calibration tables (`calibration.json`: `found:box`,
`box`, `found:boxes`, `boxes`, `multiple`, `estimate`), as `api.answer`
does. The answer shaping is `readout::answer_typed`: an edge is its
distribution's median, a box's confidence the share of 512 boxes drawn
from the four edge distributions (a Halton sequence, so the same draws
every time) that overlap it by half or more.

### 3.6 Video files

The user's decision (2026-12-26): a third-party library is acceptable when
it is appropriately licensed, common and well tested, and a video decoder
is accepted on those terms. The options, for decoding a caller's video
file inside a server:

| Option | Licence, and what it does to gds | How it builds here | Codecs | Attack surface |
|---|---|---|---|---|
| **FFmpeg as a separate program** (chosen) | none on gds: the server runs the `ffmpeg` and `ffprobe` an operator installed, as another process. gds neither links nor ships them, so its Apache-2.0 terms and what it may distribute do not change, whatever the FFmpeg build's licence (this machine's is a GPL build) | nothing to build: no crate, no header, no system package to install. Present on this machine already; an image that wants video files adds the distribution's `ffmpeg` package | whatever the installed build has; gds takes H.264, HEVC, VP8, VP9, AV1, MPEG-4 in MP4 / MOV and WebM / Matroska | the parsers run outside the server process, with an empty environment, one readable input, a time limit and a bound on output; a crash is a 400 |
| FFmpeg's libraries linked in (`ffmpeg-next` / `ffmpeg-sys-next`) | LGPL 2.1+ at best, GPL when the library build enables GPL parts: linked into `gds`, the binary must then be distributed under those terms (LGPL: relinkable; GPL: the whole binary) | needs `libavcodec-dev` and its siblings (not installed; no sudo here) or a source build of FFmpeg | the same as the program | decoders run inside the server: a memory-safety bug in a codec is a bug in gds |
| `openh264` crate (Cisco's decoder built from bundled C++) | BSD-2 for the source. Cisco's patent cover applies to Cisco's prebuilt binary only, not to a source build | builds from the cargo registry (C++ compiler, optionally nasm) | H.264 only; a demuxer crate (`mp4`, `matroska-demuxer`) for each container on top | in-process C++ parsing untrusted bytes |
| Pure-Rust decoders | permissive | cargo only | none known for H.264 or HEVC that is complete and maintained (`rav1d` covers AV1 only) | in-process, memory-safe |
| GStreamer bindings | LGPL plus plugins of mixed licences | system packages | wide | in-process |

Chosen: FFmpeg as a program. It is the decoder every release's own loader
wraps (PyAV, torchcodec and decord are FFmpeg's libraries), so it is the
most used and most tested option there is; it costs the project no licence
obligation and no dependency; and it puts the largest untrusted-input
parsers in the stack in a process that is not the server. No cargo feature
is needed because nothing is compiled in: a build of gds is the same with
or without it, and a server without `--ffmpeg` serves frames plus `fps`
exactly as before. The cost is two process starts a video (0.08 s to probe
and 0.21 s to decode 16 of the example clip's 128 frames, measured here)
and an operator who must install FFmpeg (5.1 or later, for `-fps_mode`)
where video files are wanted.

What gds does with a video file (`src/media/clip.rs`):

1. Bounds before anything is run: the bytes (`--max-video-bytes`), and the
   container, told from the first bytes by gds itself: `ftyp` at offset 4
   (MP4 / MOV) or the EBML magic (WebM / Matroska). Nothing else is passed
   on. This is the SSRF rule again: FFmpeg, left to guess, reads HLS
   playlists and concat scripts that name other files and URLs. gds forces
   the demuxer (`-f mov` or `-f matroska`) and gives the process
   `-protocol_whitelist file`, so the one input file is all it can open.
2. Inline bytes are written to a file in a new folder only the server's
   user can enter (mode 0700, the name never reused), removed when the
   request ends. A `path` is confined to `--media-dir` like a picture's.
3. `ffprobe` reads the first video stream's codec, size, frame count and
   average rate. Refused: another codec, a frame over `--max-image-pixels`,
   a clip over `--max-video-seconds`. The frame count is the one the
   container records (what the releases' loaders read); a container that
   records none (fragmented MP4, WebM) has its packets counted.
4. The family samples: d1 takes `int(frames / rate * 2)` frames, at least 4
   and at most 768, at `linspace(0, frames - 1, n).round()`: the release's
   own `sample_frames` on the same two numbers. More than `--max-frames`
   is refused before any frame is decoded.
5. `ffmpeg` decodes with `select` on exactly those frame numbers (frames
   are counted as decoded, from the start of the stream, as PyAV's loop
   counts them), converts to 8-bit RGB and writes raw frames to a pipe. gds
   reads exactly `frames x width x height x 3` bytes; one more, or the time
   limit, and the process is killed. Rotation metadata is not applied
   (`-noautorotate`): the releases' loaders do not apply it either.
6. From there the frames go through the same processor as frames sent with
   `fps` (section 4).

Left open, and said plainly: **the colour conversion.** A decoder's output
is YUV; the RGB the model sees depends on how the loader converts it. gds
asks FFmpeg for its default conversion with bilinear chroma (`-sws_flags
bilinear`), which is what PyAV's `to_ndarray(format="rgb24")` is understood
to do. That could not be checked: the reference environment has no video
loader (no PyAV, torchcodec, decord or OpenCV), and installing one is a
download this job may not make. So the gate for video files (section 7)
holds the sampling, the timestamps and everything after the decoder to the
release exactly, and the decoded pixels to FFmpeg's own. If the release's
loader converts colour differently, a video file's pixels differ from the
release's by a level or two in places; frames sent as PNG are exact either
way.

Not done for video files: a resource limit on the decoder beyond time and
output size (no memory cap: that needs `setrlimit` and the `libc` crate, or
a container limit, which is where it belongs), and running it under another
user (needs privileges gds does not have).

## 4. The processor in the host: what was reproduced and how it is proven

`src/media/` (shared) and `src/family/vision.rs` (d1's processor).

A picture goes through, in the release's order:

1. decode to 8-bit RGB as Pillow's `Image.open(...).convert("RGB")` does:
   grey replicated, palettes looked up, alpha dropped without blending,
   16-bit colour cut to its high byte, 16-bit grey clipped at 255;
2. `media.cap_pixels`: over 1,638,400 pixels, Pillow's bicubic resize
   (22-bit fixed-point coefficients) down to that many;
3. `smart_resize`: height and width to multiples of 32 with 65,536 to
   16,777,216 pixels (Python's `round`: halves to the even neighbour);
4. torchvision's bicubic resize with antialiasing on the 8-bit tensor
   (16-bit fixed-point coefficients whose precision depends on the largest
   coefficient of the pass);
5. `(x - 127.5) / 127.5` in float32, patches of 16 x 16 as
   `[channel][time][y][x]` with the picture repeated over time, rows in
   merge-block order;
6. the markup `<|vision_start|>` + one `<|image|>` per four patches +
   `<|vision_end|>` at the head of the user turn.

A video's frames are sampled (`numpy.linspace(...).round()`, 2 per second of
the clip, 4 to 768), sized together, padded to an even count with the last
frame, paired; each pair is written as `<T seconds>` (the mean of its two
frame times, one decimal) and its `<|video|>` tokens, the whole between one
more `<|vision_start|>` and `<|vision_end|>`.

**One fact about the reference itself.** torchvision resizes an 8-bit
tensor in integers only on a processor with AVX2; elsewhere it resizes in
float32 and rounds, and the two differ by one level in some pixels. So the
release's "own" pixels depend on the machine that runs it. gds reproduces
the AVX2 path (every x86 server of the last ten years), on any machine.

**The gate.** `calib/media_ref.py` runs the release's own reader and
processor (no model) over a request file and writes every sequence's tokens
and the pixel tensors; `gds media --expect ... --expect-pixels ...` compares.
Reference: torch 2.16.0, torchvision 0.29.2, transformers 5.19.0, Pillow
13.0.0, AVX2.

| | |
|---|---|
| Requests | 47: 39 single pictures, 2 with several pictures or none of state, 1 with 20 questions (two sequences), 5 videos (9, 7, 5, 2 frames; 0.5 to 30 fps), 1 video and picture together |
| Pictures | synthetic (gradients, hard edges, one-pixel stripes, noise): 1 x 1, 5 x 7, 31 x 33, 100 x 100, sizes that need no resize, 1280 x 1280, 1281 x 1279, 1920 x 1080, 4000 x 3000 (capped), 2000 x 12, 10 x 1990, 64 x 12800, 1024 x 31; PNG grey at 1, 2, 4, 8 and 16 bits, palette, palette with transparency, grey with alpha, RGBA, 16-bit RGB and RGBA; JPEG 4:2:0, 4:2:2, 4:4:4, progressive, grey, odd-sized; and `examples/assets/parcels.jpg` of the SenseNova release (a photograph) |
| Refused by both | 2: a 3000 x 10 picture (aspect ratio 300), a video of one frame |
| Token ids, state lengths, groups, answer positions | equal in all 45, 19,667 tokens |
| Pixel values | equal in all 45, 90,015,744 values, **largest difference 0** |

So no resampling tolerance is needed: lossless pictures are exact. The
seven JPEG files were exact too, but that is a measurement, not a guarantee:
Pillow decodes JPEG with libjpeg-turbo and gds with `zune-jpeg`, and the
JPEG standard lets two decoders differ by a level in the inverse transform
and the chroma upsampling. `gds media --lossy-levels` is the hold for that
case (default 0). Callers who need the reference's exact pixels send PNG.

Not reproduced: PNG files with a colour profile or gamma chunk are read as
their stored values (Pillow does the same); CMYK JPEGs are refused; EXIF
orientation is not applied (Pillow does not apply it either on `open`).

## 5. The vision tower: float on the backend, and how close it is

`src/family/d1/tower.rs` drives the backend at the stage level, one frame
at a time, with the level-3 operations of section 3.3. The weights are the
release's 138 vision tensors (tower and projector, 189,380,352 values,
bfloat16), copied byte for byte by `calib/vision_pack.py`, which reads its
output back and compares every tensor's bytes with the release's. Three
weights of one input are stacked into one tensor by joining their bytes
(Q, K and V; the feed-forward's two input projections): a copy, not
arithmetic. Nothing on the vision path is quantized or rounded.

    python3 calib/vision_pack.py <release folder> d1-2b.vision.safetensors
    python3 calib/vision_pack.py <release folder> out.d1q.safetensors --into d1-2b-w8a8.d1q.safetensors
    gds serve --model d1-2b-w8a8.d1q.safetensors --vision d1-2b.vision.safetensors ...

The first writes the section as a file of its own (379 MB) for `--vision`;
the second writes a copy of a model file with the section inside it. The
published text-only files are untouched and keep loading.

**Gate 1: the features, before any language layer.** `calib/vision_ref.py`
records what the release's float32 model hands its language model (the
projector's output, through a hook); `gds vision --expect` compares what the
backend computes for the same request.

| | |
|---|---|
| Requests | 44 of the 47 of section 4 (38 with pictures, 6 with video frames), 14,587 feature rows of 2,048 values |
| Relative error of a request's features, `|ours - theirs| / |theirs|` | mean 7.1e-6, worst 2.7e-5 (held to 1e-3) |
| Largest absolute difference of one value | 5.3e-5 |
| Lowest cosine of any one feature row | 0.9999999 |

That is float32 summation order and nothing else: the CPU backend adds in a
different order from the reference's BLAS.

**Gate 2: the answers, with the integer language model in between.** The
release's float32 model answers through its own `system_one`
(`calib/vision_ref.py`); gds answers the same requests with the 8-bit
language model (`d1-2b-w8a8`) and the float tower on the CPU backend
(`gds check --requests --expect`). Eight questions a request (five `noul`,
two `choice`, one `score`) about the picture or clip.

| | Media requests (this work) | Text only, 639 real requests ([d1.md](d1.md)) |
|---|---|---|
| Answers | 352 (44 requests) | 3,333 |
| Mean difference from the float model | 0.0041 | 0.0049 |
| 99th percentile | 0.022 | 0.029 (against the simulation) |
| Largest | 0.033 | 0.069 (against the simulation) |
| Decisions changed | 1 of 352 (0.28%): no `noul` across 0.5 of 220, 1 `choice` / `score` pick of 132 | 2 of the 449 decisions a caller acts on (0.45%) |
| Pictures only | 304 answers, mean 0.0042, largest 0.033 | |
| Video frames only | 48 answers, mean 0.0034, largest 0.012 | |

So an 8-bit language model calibrated on text alone reads picture rows as
well as it reads text rows: the same order of difference from float, on
every figure. `gds check` passes with the holds it applies to text (mean
0.01, 99th percentile 0.06, largest 0.15, 1.5% changed).

What this sample is and is not: 37 synthetic pictures and one photograph,
answered by the model with whatever confidence it has. It measures how far
the integer build moves the float model's answers, which is what a
conversion has to prove. It says nothing about whether the model's answers
about pictures are right; that is the release's to show.

**Every level, both forms of the file.** Three picture requests answered at
the stage, block and whole-forward levels, from the model file with the
vision section inside it, give the same answers to the last digit as the
stage level with the section in its own file: the feature scatter between
the embedding and the first layer is one operation at each level
(`glint_scatter`, or `glint_graph_run_features`).

**Text is where it was.** `cargo test --release` passes; `gds check
--golden` for d1 w8a8 on CPU passes as before (142 of 142 GEMMs bit-exact,
the quantizer within its holds), with the old model file and with the one
carrying a vision section; a CPU library built before level 3 still loads
and serves text. 136 real text requests answered by this build (713
answers) sit at mean 0.0052, 99th percentile 0.026, largest 0.036 from the
Python simulation of the same file, 2 decisions changed: the figures the
README has for the text-only build (0.0052 / 0.029 / 0.069).

**Speed, CPU backend, 10 threads of a loaded EPYC 7532.** The tower took
369 s for the 44 requests (58,348 patches: about 160 patches a second, so
about 6 s for a 512 x 512 picture and 25 s for 1024 x 1024); the language
model another 189 s. PyTorch's float32 model did the same 44 requests end
to end in 356 s on the same threads. The CPU backend is the reference
implementation, as for text: exact, not fast. Its float `glint_linear` is
plain loops; the cards have fast float GEMMs and are where this should run.

## 6. Box and boxes, and the other slot reads

Served for d1: `box`, `boxes` (one picture in the request, as the release
requires), multiple choice and the ranged `number`. All four are the same
machinery (section 3.5), so the last two came with the first two at no
further cost and work on the text-only build too.

**Tokens.** `gds media` against the release's own reader (`calib/media_ref.py`),
now comparing every answer position and the tokens scored at each:

| | |
|---|---|
| Requests | 17: boxes and box questions on a photograph and synthetic pictures, alone, with a state, mixed into a set of 20 questions (two passes); `max` 1, 2, 3, 4, 15, 16 and unset; multiple choice with quoted and special-token option names; estimates read as number tokens (steps of 1, 5, 10) and as codes (128 values, halves, negatives, 1e-5 steps, millions) |
| Refused by both | 6: a box with two pictures, with none, with only a video; a step that does not divide its range; an empty range; `max` 17 |
| Token ids, state lengths, groups | equal in all 11, 9,487 tokens |
| Answer positions, and the tokens read at each | equal: 447 positions |

**Answer shaping.** `tests/data/typed_answers.json` holds what the
release's own `box.py` and `grid.py` return for inputs built from exact
arithmetic (boxes drawn, crossed edges, absent, several blocks, the
estimate's quantiles through a table read backwards, `math.fsum`, Python's
`format(x, "g")`). The unit tests require the same JSON, value for value.

**Answers.** The release's float32 model against gds with the 8-bit
language model, CPU: 23 requests, 171 typed and plain answers; the
photograph of the SenseNova release (`parcels.jpg`), twelve variants of it
(crops, mirrors, half and double size, rotated, grey) and synthetic
pictures. `gds check` judges a box by its presence, which is a probability
like any other; `calib/typed_stats.py` adds the parts that are not.

| | |
|---|---|
| `gds check` (presence of boxes, option probabilities) | 171 answers: mean 0.0029, 99th percentile 0.020, largest 0.038: PASS on the text holds |
| A box's `found` | 80: mean 0.0017, largest 0.020 |
| A `boxes` block's presence | 181: mean 0.0018, largest 0.038 |
| Box drawn or not (`found` across 0.5) | 0 of 80 changed |
| `boxes` count | 0 of 32 changed |
| Edges, every box both drew (155) | median 0.002 of the picture, 90th percentile 0.027, largest 0.263 |
| Edges, boxes the float model is at least 0.5 confident of (94) | mean 0.0026, 90th percentile 0.008, largest 0.038 |
| Confidence | median 0.0016, 90th percentile 0.030, largest 0.24 |
| Multiple choice, each option's probability | 57: mean 0.0016, largest 0.013; 0 of 14 option sets changed |
| Estimates | 1 of 25 medians changed (by one step of a 128-value grid), 1 of 50 interval ends |

The large edge and confidence differences are all on boxes the float model
itself is unsure of (confidence under 0.3): an edge is a median, and when
its distribution has two humps a small change moves the median from one to
the other; the confidence is a count of drawn boxes over a threshold. A
caller that thresholds on `confidence` is not exposed to them.

Not served: `text`, `number` without a range, `date` (section 1.2). An
edge read as codes (a checkpoint without `d1_numbers`) or inside its bin
(`d1_box_edges: interp`) is refused at load: d1-2B is neither.

## 7. Video

**Frames with `fps`.** Section 4 holds the sampling, pairing, timestamps and
pixels to the release exactly (5 video requests); section 5 holds the
features and the answers (48 answers, mean 0.0034 from the float model).

**Video files** (section 3.6), `gds media` with `--ffmpeg`: each file is
given to gds as a path or inline, and to the release's own video processor
as every frame of the file (decoded once by the same FFmpeg, as PNG) with
the container's frame count and rate, so that the release's `sample_frames`
does its own picking.

| | |
|---|---|
| Files | the SenseNova release's `examples/assets/conveyor.mp4` (H.264, 512 x 288, 16 fps, 128 frames, 8 s) and seven made from it: HEVC in MP4; VP9 in WebM; fragmented MP4 (no frame count in the header); H.264 at 29.97 fps with B-frames, 320 x 240, 105 frames; a 7-frame clip (fewer than the sampler's minimum of 4 pairs); H.264 in Matroska at 1280 x 720 tagged BT.709; one with a 90 degree rotation tag |
| Requests | 10: the eight as paths, and the short clip inline (a data URL in `media`; bare base64 in `videos`) beside a picture |
| Sampled frames, timestamps, token ids | equal in all 10 (10,046 tokens) |
| Pixel values after the processor | equal in all 10: 54,657,024 values, largest difference 0 |
| Features against the float model (`gds vision`) | 10 requests, 8,896 feature rows: relative error mean 4.9e-6, worst 8.0e-6 |
| Answers against the float model | 20 answers: mean 0.0031, largest 0.025, 0 changed (too few to judge on their own; with the 48 above the picture is the same) |

Refused with HTTP 400, each checked: an HLS playlist and an FFmpeg concat
script named `.mp4` (not a container gds passes on); Motion JPEG (codec not
taken); a file cut short and random bytes behind an MP4 header (FFmpeg
fails; "could not be read"); a clip longer than the limit; a clip that
samples to more frames than `--max-frames`; any URL; a path outside the
media folder; a picture's bytes; `frames` together with a file; a video
file on a server without `--ffmpeg`. No temporary folder is left behind.

The one thing not held to the release is FFmpeg's YUV to RGB conversion
against the release's loader (section 3.6).

## 8. Endpoints

Nothing that existed changed: `POST /v1/systemone`, `GET /health`,
`GET /healthz`, `GET /v1/models` answer as before, and a request without
media is byte for byte the request it was.

| Endpoint | What it does |
|---|---|
| `POST /v1/systemone` | as before, and `media` (or `images` and `videos`) and the typed questions of section 2 |
| `POST /v1/systemone/batch` | `{"requests": [<a systemone body>, ...]}`, 64 at most. Each is validated, run and answered on its own, in order. The reply is `{"model", "responses": [...], "usage"}`; a refused request has its `error` object in its place and the others still run, so the HTTP status is 200 unless the batch itself is malformed. `usage` sums the tokens and counts the refused. This is the release's `system_one_batch`; it saves the caller round trips, not device time (one request runs at a time) |
| `POST /v1/tokens` | a systemone body in; out, without running the model: `input_tokens` (media included), `max_tokens`, the forward passes (`tokens` and `questions` each), and each media item as the processor sized it (`frames`, `patch_grid`). The request is validated exactly as `/v1/systemone` validates it, so it is also a dry run. The release's `tokens()` |
| `GET /v1/capabilities` | the model, family and backend; the question types this checkpoint reads; `set_size`, `max_tokens`; `media`: whether it is served and, if not, why (no vision weights, a backend without level 3), else the kinds, forms, limits, and for video whether files are decoded, with the containers and codecs; and this list of endpoints. A caller asks once instead of finding out with a 20 MB request |

Not added, and why: multipart upload (a parser crate to save a third of the
bytes of a body that already fits); an OpenAPI document; per-call read-out
options (`score_readout`, `abstain_below`); SenseNova's route names
(`/v1/decisions`, `/v1/decide`) and answer profiles, which belong with that
family's port.

## 9. What a device backend must implement for the vision path

Nothing in the vision path is integer, so nothing here touches a backend's
integer kernels. A backend (SYCL, HIP, CUDA, Vulkan) serves pictures when
it does the following, as all four do today (9.2), and Metal with small
random models. One that does not still loads and serves text, and `gds`
refuses media on it with HTTP 400 naming the first missing operation
(`GET /v1/capabilities` says so too).

1. **Export the seven level-3 functions** of `kernels/glint_backend.h`
   (`glint_scatter`, `glint_layernorm`, `glint_gelu`, `glint_merge_rows`,
   `glint_conv2d_gate`, `glint_attention_prepare_axial`,
   `glint_graph_run_features`) and report feature level 3 with their
   `GLINT_OP_*` bits. A library that exports `glint_scatter` must export
   all seven; one it cannot do yet returns `GLINT_E_UNSUPPORTED` and leaves
   its bit clear. `glint_graph_run_features` is optional
   (`GLINT_FEATURE_GRAPH_FEATURES`): without it the host drives requests
   with media at the block level.
2. **Float32 buffers, if its working precision is float16**
   (`glint_buffer_alloc_f32`, flag `GLINT_FEATURE_BUFFER_F32`). Float16
   buffers do not hold the tower to 1e-3: section 9.1 has the measurement.
   The host allocates the tower's buffers with this function when the
   backend reports the flag and a working precision below 32 bits; the
   weights stay as the backend keeps them (float16 on a card: that costs
   nothing measurable). The functions that take such a buffer are listed
   in the header: read, write, free, `glint_linear`, `glint_linear_bias`,
   `glint_rmsnorm`, `glint_add`, `glint_swiglu`, `glint_attention` under
   the set mask without a gate, the six operations below, and
   `glint_scatter` from a float32 source into the language model's rows.
   Everything else refuses one with an error.
3. **The six operations, on buffers of either kind:**

   | Operation | Size at d1's largest picture (6,400 patches) | Notes |
   |---|---|---|
   | `glint_conv2d_gate` | [6400, 3072] in, [6400, 1024] out, a 3 x 3 kernel a channel | rows are in merge-block order; the header gives the index formula. One gather per tap, or a reorder to raster and back |
   | `glint_attention_prepare_axial` | [6400, 2048] in place | RMS-norm each of 16 Q and 8 K heads over its 64 values, then rotate pairs (i, i + 32): the first 16 pairs by the row's angle, the last 16 by the column's |
   | `glint_layernorm` | [6400, 1024] | mean and variance over the row, weight and bias |
   | `glint_gelu` | [1600, 4096] | the erf form, not the tanh approximation |
   | `glint_merge_rows` | [6400, 1024] to [1600, 4096] | a reshape where rows are contiguous |
   | `glint_scatter` | up to 1,600 rows of 2,048 into the embedding rows | |
4. **What it already has is used much harder.** The tower calls the
   existing float operations at sizes the text path never reaches:
   `glint_linear` with float weights up to [5120, 1024] on 6,400 rows
   (about 12 million multiply-adds a patch a layer, 14 layers, four
   patches a picture token: 0.65 x 10^9 float multiply-adds a picture
   token in the tower's GEMMs, against 1.5 x 10^9 integer ones a token in
   the language model), and
   `glint_attention` with the set mask over 6,400 rows, every row seeing
   every row. The score matrix whole is 16 x 6400 x 6400 values: a backend
   that materialises it must report `attention_query_rows` so the host
   feeds it in ranges, as it does for long text. `max_rows` bounds a
   frame's patches as it bounds tokens; gds refuses a larger picture with
   HTTP 400.
5. **Memory.** The vision weights are 0.38 GB in bfloat16 (0.76 GB if the
   backend widens them to float32), on top of the model. Working buffers at
   6,400 patches are about 0.4 GB in float32; a backend that recycles
   request memory by size class holds about 1 GB (section 9.2).
6. **Prove it, in this order** (the skill `glint-add-model` has the
   procedure for an operation on a card):
   `cargo test --release --test backend_conformance` with the backend
   selected (the level-3 cases compare each operation with plain
   arithmetic); then `gds vision --expect` on the card against the
   reference features, held to 1e-3 relative (the CPU backend is at 7e-6 in
   float32, the cards with float32 buffers at 5e-6 to 1e-5); then `gds check --requests --expect` on requests with media,
   held as text is. The reference files are made once on CPU
   (`calib/vision_ref.py`) and serve every backend.

**For an audio encoder** (d1-Omni-2B) a backend needs three things more, all in
the header's last section: `glint_conv2d_depthwise` and `glint_silu`
(`GLINT_OP_CONV2D_DEPTHWISE`, `GLINT_OP_SILU`; exported together), and
`GLINT_FEATURE_CAUSAL_F32`: `glint_conv_gate`, `glint_attention_prepare` and
`glint_attention` under the window mask without a gate, on float32 buffers. The
host asks for them only when it is given audio weights; without them it serves
everything else and refuses audio, naming what is missing. Largest shapes: a
piece of 66 tokens, so 16,896 rows of 256 in the first convolution, and 32 keys a
query in the attention.

### 9.1 Float16 buffers do not hold the tower

Measured on CPU with a scratch copy of the reference backend that rounds
buffers to float16 after each operation (10 requests; the hold is 1e-3
relative on the features):

| What is rounded to float16 | Relative error of the features |
|---|---|
| every buffer of the tower | mean 4.2e-3, worst 9.0e-3 |
| the outputs of `glint_add` alone | worst 1.0e-3 to 1.5e-3 |
| add and the norms | worst up to 3.6e-3 |
| the linears, SwiGLU, GELU and the convolution | worst 1.2e-3 to 3.3e-3 |
| attention and its prepare | worst up to 1.6e-3 |
| the pixel values written to the device, alone | worst up to 8.3e-3 |
| the weights only (bfloat16 held as float16), buffers float32 | mean 3.5e-6 |

No single group can stay float16, so the tower's buffers are float32 on
every backend and its weights are whatever the backend holds (float16 on
the cards). The language model's buffers are unchanged: the features are
scattered from float32 into its float16 rows.

### 9.2 What each backend does, and what it measures

Same model (d1-2b w8a8), same 44 requests with media (14,587 feature rows,
27,433 tokens) and 29 typed requests as section 5, same references.
`gds check --golden` stays bit-exact on all 142 GEMMs on every backend
below, at the block and stage levels and with the vision weights loaded;
the text sample (158 requests, 804 answers) passes its holds.

| Backend, card | Conformance | Features (held to 1e-3) | Media answers, 352 (CPU: 0.0041 / 0.033 / 1) | Typed answers, 171 | Tower, 44 requests (CPU 369 s) | Whole media set (CPU 558 s) | Card memory, peak (text only) |
|---|---|---|---|---|---|---|---|
| SYCL, Arc Pro B70 | 16 of 16 | mean 5.0e-6, worst 1.8e-5 | mean 0.0045, largest 0.027, 2 changed | mean 0.0029, largest 0.028, 1 changed | 9.9 s (37x) | 10.9 s (51x) | 3.23 GiB (1.93 GiB) |
| HIP, Radeon AI PRO R9700 | 16 of 16 | mean 8.3e-6, worst 1.9e-5 | mean 0.0040, largest 0.035, 1 changed | mean 0.0029, largest 0.027, 2 changed | 10.2 s (36x) | 12.0 s (46x) | 3.47 GiB (4.88 GiB on long text: the text peak is the higher one) |
| CUDA, RTX 4090 (150 W cap) | 16 of 16 | mean 8.6e-6, worst 1.8e-5 | mean 0.0045, largest 0.054, 1 changed | mean 0.0028, largest 0.020, 2 changed | 5.2 s (71x) | 7.0 s (80x) | 3.64 GiB (2.83 GiB on the text sample) |
| Vulkan, Arc Pro B70 | 16 of 16, also with `float=32` | mean 8.7e-6, worst 1.8e-5 | mean 0.0045, largest 0.043, 2 changed | mean 0.0032, largest 0.031, 2 changed | 10.9 s (34x) | 14.4 s (39x) | 2.99 GiB (2.26 GiB) |
| Vulkan, R9700 | 16 of 16, also with `float=32` | mean 8.6e-6, worst 1.8e-5 | mean 0.0047, largest 0.035, 3 changed | mean 0.0031, largest 0.035, 1 changed | 11.8 s (31x) | 14.8 s (38x) | 2.95 GiB (2.99 GiB) |
| Vulkan, RTX 4090 | 16 of 16, also with `float=32` | mean 9.2e-6, worst 1.7e-5 | mean 0.0046, largest 0.045, 1 changed | mean 0.0029, largest 0.032, 3 changed | 6.3 s (58x) | 9.6 s (58x) | 3.01 GiB (3.05 GiB) |

| Backend | How it does it |
|---|---|
| SYCL (Intel Arc) | `gsk_vision.hpp`. Float32 `glint_linear` as an explicit-register kernel (4 rows by 4 outputs a thread, float16 weights widened in registers), 16 times the rate of one work item a value (option `vision=plain` keeps that form as a reference). All-to-all attention streams its softmax, 4 query rows a thread: nothing of T x T is stored, so `attention_query_rows` stays 0. No whole forward with features: media is driven at the block level |
| HIP (Radeon) | `kernels/glint_vision_gpu.h`, shared with CUDA. The float32 product is a tiled kernel (a block of 256 threads owns 64 rows by 64 outputs, K through shared memory 32 at a time, float16 weights widened as they are loaded). Attention is that product twice a head with a softmax kernel between: scores of a range of query rows against every key in request memory (at most 256 MiB, so it chunks itself and `attention_query_rows` stays 0), then the weighted sum of the values. A first version that kept a query row and its output in a thread's registers was 11 times slower on this card |
| CUDA | The same kernels as HIP. The products could go through cuBLAS with the weights widened; the tiled kernel reads them as float16 and keeps the tower's weights at one copy |
| Vulkan | Eight shaders: `gemm32.comp` (the tiled float32 product, for the linears with the device's float16 weights and for both products of attention), `softmax32.comp`, `scatter.comp`, `layernorm.comp`, `gelu.comp` (GLSL has no erf: a Chebyshev fit of erfc good to 1.2e-7 of the value), `conv2d.comp`, `axial.comp` (angles from a table the host computes, as for the text rotary embedding); a merge of rows is a buffer copy. On a float16 device the stages over float32 buffers are the float32 builds of the shaders, and tensors of up to 131,072 values (norm weights, biases, kernels) are kept in float32 as well. With `float=32` every buffer is float32 already |

## 10. Should the vision tower become integer?

Today it is float, exact to 7e-6 against the release, and it is 0.38 GB.
Per picture token its GEMMs cost 0.65 x 10^9 multiply-adds, a little under
half of what the language model spends on that token (1.5 x 10^9), in
float where the language model is integer. On the cards (9.2) the tower took
9.9 of 10.9 seconds with SYCL on an Arc Pro B70, 10.2 of 12.0 with HIP on an
R9700 and 5.2 of 7.0 with CUDA on an RTX 4090, for 44 requests that are mostly
picture. So for such requests the tower is most of the time. How much of it
integer products would save is not measured.

For doing it, the route is the one the language model took, and no
other: **calibrated** integer weights and activations, every quantized
tensor fitted against real activations. Rounding the weights is not an
option in this project, at any width, for any purpose.

Calibration needs pictures that look like the ones the server will be
asked about. There is no such set: the request sets of this work
are 37 synthetic pictures, one photograph and its variants, which are right
for proving arithmetic and wrong for fitting activation ranges. The options:

1. **Wait for real picture traffic**, log it (privately, as the text
   requests are), and calibrate on it. The right distribution; costs time
   and a consumer that sends pictures.
2. **A public picture set** under a licence that allows it (the release's
   own `box.py` cites COCO val as its box distribution, so that is what
   the model was shaped on). Close to right; it is a download and a
   licence decision this job could not make.
3. **Keep the tower float** and quantize nothing. Costs 0.38 GB and the
   float GEMM time; loses no accuracy. This is the state now.
4. Synthetic pictures as calibration data: rejected. It would fit the
   quantizers to pictures no caller sends.

What an integer tower would need beyond data: its 85 linear weights (the
patchifier, five in each of 8 convolution layers, seven in each of 6
attention layers, the projector's two) fitted by the existing
pipeline (`calib/calibrate.py`: per-input signs and step, per-row weight
scales) with a picture set in place of the text set; the convolution, the
norms, the rotary step and the attention scores stay float, as the
corresponding parts of the language model do. No new ABI: the integer
GEMM, quantizer and weight types exist. The evidence it would have to
meet is section 5's: features within a stated distance of float and the
answers within the holds, on pictures held out from the calibration set.

Option 3 holds until somebody serves enough pictures to need more; then
option 1 or 2. That choice is open.

## 11. Not done

- `glint_graph_run_features` on the device backends: requests with media
  are driven at the block level there.
- `text`, `number` without a range, `date`: the pointer read-out.
- The colour conversion of video files against the release's own loader
  (section 3.6): no loader in the reference environment.
- A memory limit on the FFmpeg process.
- WebP pictures (SenseNova's server takes them; d1's examples do not need
  them): a third decoder to vet.
