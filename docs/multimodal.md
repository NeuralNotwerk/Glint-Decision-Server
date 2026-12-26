# Media inputs: pictures and video

What the multimodal releases accept, what their own servers expose, and how
`gds` takes media: the request contract, where each step runs, what the
backend ABI gains, and what stays float. The model-specific part is done for
the `d1` family (LiquidAI d1-2B, an LFM3-VL model). The shared parts (the
request contract, decoding, the limits, the endpoints) are written so the
next multimodal family (SenseNova-Decision-4B) uses them unchanged.

Sections 1 to 3 are the survey and the design. Results, what is and is not
served, and what each device backend has to implement follow from section 4.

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

Types that do not need media but that gds does not serve yet:

- multiple choice (`"multiple": true`) and the estimate (`"type": "number"`
  with a `range`) are slot reads like a box: marked slots, yes/no or a
  number grid, a calibration table. They share the box machinery and are
  cheap to add after it.
- `text`, `number` and `date` without a range are pointer reads: the slot's
  hidden state against the hidden state of every state position, a span
  search, then number and date parsing (`pointer.py`, `parsing.py`,
  `json_spans.py`). That is a second read-out (the final hidden state of
  every state row, character offsets of every token, about 500 lines of
  parsing rules), not shared with the box. Not cheap; left for its own job.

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

Worth serving in gds, and added (section 6): media on `/v1/systemone`; a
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
  send instead). Each frame is a picture as above. gds does not decode video
  containers: that is a codec library (FFmpeg) inside a server that takes
  untrusted bytes, for something the caller's side does in one line. The
  release samples frames itself, so callers send the frames they have.
- Limits, all HTTP 400 with an `error` object (`invalid_request_error`),
  set by server options:

  | Option | Default | Bounds |
  |---|---|---|
  | `--max-media` | 8 | media items a request (a video counts once) |
  | `--max-frames` | 64 | frames of one video |
  | `--max-media-bytes` | 16 MiB | one picture's encoded bytes |
  | `--max-image-pixels` | 40,000,000 | one picture's decoded width x height (checked from the header, before decoding) |
  | `--max-tokens` | 32,768 | the whole sequence, picture tokens included (`exceed_context_size_error`, as for text) |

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

## 3. Design

### 3.1 Where each step runs

| Step | Where | Notes |
|---|---|---|
| Contract: `media` parsing, sources, limits | host core, `src/media/` | shared by every family |
| Decoding PNG and JPEG to 8-bit RGB | host core, `src/media/decode.rs` | crates `png` and `zune-jpeg` |
| Resampling | host core, `src/media/resample.rs` | the two resamplers the releases use, reproduced (section 4) |
| The family's processor: size rule, patches, normalisation, placeholder tokens | host, `src/family/d1/vision.rs` | token for token and pixel for pixel the release's |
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
- `"vision"` in the manifest: `{"format": "d1q-vision-1", "source": ...,
  "dtype": "BF16", "tensors": n}`. The architecture is already in `arch`
  (`vision_config`, the projector fields, the token ids).

A file without the section is what it always was and serves text. Because
the section is the same for every build of a model (w8a8, mixB), it may also
be a file of its own, given with `--vision <file>`: a safetensors file
holding only the section. The published text-only files therefore stay as
they are, and one vision file serves all of them. `calib/vision_pack.py`
writes it and reads it back.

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
only, holds on picture rows is measured (section 5), not assumed.

### 3.5 The read-out

A question may have several answer slots. The prepared request carries one
entry per slot (position, tokens to score, temperature) and how many slots
each question has; `noul`, `choice` and `score` have one, as before. A box
has five, `boxes` five a block. Typed slots are read raw (temperature 1)
and their probabilities go through the release's calibration tables
(`calibration.json`: `found:box`, `box`, `found:boxes`, `boxes`), as
`api.answer` does.

## 4. The processor in the host: what was reproduced and how it is proven

`src/media/` (shared) and `src/family/d1/vision.rs` (d1's processor).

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
