# Running `gds`

## Commands

| Command | What it does |
|---|---|
| `gds serve` | Serves `POST /v1/systemone`. |
| `gds backend` | Describes a backend's device: formats, preferred level, build. Needs no model. |
| `gds check --golden` | The hard gate of a build on a backend: integer sums bit for bit, and the quantizer. |
| `gds check --requests --expect` | Judges answers over a sample: mean, 99th percentile, largest difference, decisions changed. |
| `gds tokens` | Prints each request's token ids, or compares them with the release's own. |
| `gds media` | Compares tokens, pixels and mel frames with the release's own processor. |
| `gds vision`, `gds tower` | Compare the encoders' output with the float model's: with a model loaded, or for a vision file by itself. |

    gds backend --backend cpu --backend-dir target/backends
    gds serve --model <file.d1q.safetensors> --release <release folder> \
              --listen <addr:port> --backend cpu --backend-dir target/backends
    gds check --model <file> --release <folder> --golden <golden file>
    gds check --model <file> --release <folder> --requests <requests.jsonl> \
              --expect <answers.jsonl> --out <answers.jsonl>
    gds tokens --family <family> --release <folder> --requests <requests.jsonl> --expect <reference dump>

The limits of the answer check depend on the family (`Family::answer_holds`) and, for d1, on the backend's float precision;
`--tolerance` overrides them.

## Options for a model

- `--model` may be given several times: builds differ by hardware, and the one that suits the device is served. A model file names
  its family in its manifest; for a file packed before that, add `--family d1` (or stamp it with `calib/stamp.py`).
- `--release` is the folder with the small files of the model's release that `gds` reads (tokenizer, configuration). Our repositories on
  Hugging Face have it as `release/`. Each family's page in `docs/` says which files it reads.
- `--backend` is a name (`libglint_<name>.so`, on macOS `.dylib`, looked up in `--backend-dir`, then `$GLINT_BACKEND_DIR`, then beside the
  executable) or a path.
- `--backend-opt "key=value;..."` goes to the backend unread. The CPU backend takes `threads=N` and `kernel=...`; the others list
  theirs in `kernels/<name>/README.md`.
- `--vision` and `--audio` name the files with the model's vision tower and audio encoder. Without them media are refused.
- `--max-tokens` is the longest input accepted.

One process holds one model; two models are two processes. One pass runs on the device at a time; there is no scheduling by length, and a request whose caller has
gone is dropped, also between device calls and while it waits.

## Requests together

Requests that wait for the device, and the requests of a batch, run as one device pass where the family and the backend can do
that. A request never waits for others to arrive: the one whose turn comes takes along those already waiting, so two callers
gain nothing and eight do.

| Family | Together | How |
|---|---|---|
| `laya` | yes | every question is a sequence of its own; several requests are packed as one |
| `intern` | yes, where the backend has branched sequences (CPU, SYCL, CUDA, and any other that reports them) | each request is a causal chain; in a shared pass the chains are branches of an empty state, so no row of one sees a row of another |
| `decider`, `decider4b`, `strands` | yes, for requests that `--join-repeat` lets through | alone, a request runs its state once and its questions as branches; in a shared pass each question is a chain with the state again |
| `h2o`, `sensenova`, `pplx`, `d3` | no | full attention: every row sees the whole sequence, and the blocks take one sequence a pass |
| `d1`, `lfm2`, `nemotron` | no | not built: their convolutions and full attention run over one sequence a pass |

A request with media always runs alone. If a shared pass fails, each request of it runs alone. `GET /v1/capabilities` has,
under `together`, how many runs several requests have shared since the start and how many requests those answered.

| Option | Default | |
|---|---|---|
| `--join-rows` | 4096 on `cpu`, `sycl`, `cuda`; 0 on the others | Most rows of one shared pass; what bounds its memory (230 MiB beside the weights for a trunk 1,024 wide at 4,096 rows, RTX 4090, 2026-12-28). More requests than fit go in further passes. A backend that names the request memory a pass should fit (CUDA: its pool, `pool_mb`) has the passes cut to that as well, at 96 bytes a row for each unit of the trunk's width: 5,461 rows 1,024 wide in 512 MiB, 2,184 rows 2,560 wide. 0: every request alone (`laya` still packs its own). The HIP, Vulkan, Metal and Rockchip backends have the operations but shared passes were not run on them: give the option to try. |
| `--join-tokens` | 1024 | Most tokens of other waiting requests that a request takes along: they all wait for the longest. |
| `--join-repeat` | 64 | Most rows a request may be longer in a shared pass than alone (its state again for each question after the first). One with more runs alone. |

**The same answers.** A chain in a shared pass begins at a multiple of 16 rows and reads only its own keys, so for `intern` the
answers are those of the request alone, bit for bit, on the CPU and SYCL backends, and on CUDA with `linear=rows`: 256 of 256
numbers of 48 invented requests on each (2026-12-28), and `tests/qwen35_graph.rs` with `GLINT_TEST_EXACT=1` on a card. No
padding row is read: the up to 15 rows between two chains repeat a token, and a causal model's earlier rows cannot see them.
With CUDA's default (`linear=blas`, see its README) a shared pass differs from the request alone by float noise: mean 0.004,
largest 0.039 on those requests.

For the branched families the first question of a request is the same bit for bit, and a later one is not: in the branched
pass its keys lie at other rows than in its own chain, attention sums them in another grouping, and the last digit of that
sum moves a quantizer code now and then. Followed through Strands 2B on both cards
(`tests/model_file.rs`, `later_questions_against_their_own_chains`): the state's rows and the first question have every code
of all 96 GEMM inputs the same; a later question first differs at the output of the first attention layer (`L3.attn_out`;
the 12 inputs before it are the same), in 46 to 143 of about 117,000 codes, each by one step. Answers: 48 invented requests,
mean 0.003, largest 0.013 (Arc Pro B50) and 0.016 (RTX 4090), no decision changed.

Against the float32 reference on held-out real requests (2026-12-28; the counts are of answers; "changed" are decisions),
alone and with 8 and 32 callers at `--join-tokens 8192`:

| | alone: mean / p99 / max / changed | 8 callers | 32 callers |
|---|---|---|---|
| Intern 0.8B, RTX 4090 (264) | 0.0115 / 0.039 / 0.042 / 5 | 0.0116 / 0.039 / 0.042 / 6 | 0.0116 / 0.039 / 0.042 / 6 |
| Intern 0.8B, Arc Pro B50 (264) | 0.0120 / 0.039 / 0.039 / 6 | the same | the same |
| decider-0.8b, RTX 4090 (251) | 0.0145 / 0.079 / 0.104 / 2 | 0.0143 / 0.079 / 0.104 / 2 | 0.0143 / 0.082 / 0.104 / 2 |
| decider-0.8b, Arc Pro B50 (251) | 0.0140 / 0.078 / 0.093 / 3 | 0.0142 / 0.078 / 0.093 / 3 | 0.0143 / 0.091 / 0.099 / 3 |
| Strands 2B, RTX 4090 (699) | 0.0051 / 0.022 / 0.027 / 5 | 0.0050 / 0.022 / 0.027 / 4 | 0.0050 / 0.022 / 0.027 / 4 |
| Strands 2B, Arc Pro B50 (699) | 0.0049 / 0.023 / 0.033 / 5 | 0.0049 / 0.023 / 0.033 / 5 | 0.0049 / 0.023 / 0.033 / 5 |
| kev 4B, Arc Pro B50 (204, the 67 requests of at most 4,096 tokens) | 0.0110 / 0.054 / 0.067 / 5 | 0.0110 / 0.054 / 0.067 / 5 | 0.0112 / 0.055 / 0.067 / 5 |

The alone columns are the published figures of these builds where the card is the same. These requests are long (median
1,500 to 1,750 tokens; Strands 917), so with the default `--join-tokens` few of them are taken along; with 8192, 86 of 87
Intern requests were answered by shared runs, and 9 to 14 of the others' (their requests of several questions over a long
state run alone).

**What it gains** (calibrated 8-bit builds, invented requests of about 250 tokens, 2026-12-28; the cards were shared with
other servers):

| | one at a time | 8 callers | 32 callers | batch of 8 | batch of 32 |
|---|---|---|---|---|---|
| Intern 0.8B, RTX 4090 | 85 requests/s | 139 | 144 | 41 ms (was 94) | 216 ms (was 382) |
| Intern 0.8B, Arc Pro B50 | 41 requests/s | 62 | 63 | 114 ms (was 192) | 474 ms (was 786) |
| Strands 2B, Arc Pro B50 | 31 requests/s | 47 | 52 | 148 ms (was about 254) | 605 ms (was about 1,010) |
| Strands 2B, RTX 4090 | 80 requests/s (91 with 8 callers and no sharing) | 107 | 112 | 60 ms (was 86) | 262 ms (was 341) |

The rows are with every option at its default, but: the Strands row of the B50 with `--join-repeat 192` (its batch of 8
before there was that option), and the Strands row of the 4090 with its tables on the host and `pool_mb=700`.

`--join-repeat`, from batches of 8 Strands 2B requests of two and of three questions over states of 16 to 1,024 tokens, shared
pass against one at a time (ms; a ratio under 1 is a gain):

| rows repeated a request | Arc Pro B50, 2 questions | B50, 3 questions | RTX 4090, 2 questions | 4090, 3 questions |
|---|---|---|---|---|
| 16 | 146 / 241 (0.60) | | 54 / 78 (0.69) | |
| 32 | 175 / 258 (0.68) | 214 / 276 (0.78) | 65 / 85 (0.76) | 74 / 99 (0.74) |
| 64 | 222 / 276 (0.80) | 248 / 295 (0.84) | 85 / 107 (0.80) | 115 / 113 (1.02) |
| 96 | 268 / 300 (0.89) | | 111 / 110 (1.00) | |
| 128 | 317 / 328 (0.97) | 318 / 325 (0.98) | 137 / 130 (1.05) | 191 / 127 (1.50) |
| 192 | 433 / 377 (1.15) | 407 / 343 (1.19) | 182 / 153 (1.19) | 209 / 139 (1.51) |
| 512 | 936 / 661 (1.42) | 754 / 466 (1.62) | | 408 / 197 (2.07) |

Eight requests of one question: 97 ms together, 232 ms one at a time (B50). On the RTX 4090 Strands ran with its tables on
the host and 256 MiB of request memory, beside two other servers. These were measured before shared passes were cut to the
backend's pool, when a pass that did not fit it was slow (state of 96 tokens, 2 questions: 169 ms; 111 ms with 700 MiB;
115 ms with 256 MiB now). The 4090's 2-question column from 96 rows on is with 700 MiB; its 3-question column is with
256 MiB throughout and was slowed by that, from 64 rows on at the latest. So the break
is near 128 rows on the B50 and near 96 on the 4090, and the default is 64.

## Endpoints

The API is the one the llama.cpp server gives for d1: the same request and response JSON with `usage`, and HTTP 400 with an
`error` object for a bad request or an over-long input.

| Endpoint | |
|---|---|
| `POST /v1/systemone` | One request: a `state`, its `media` if any, named `questions`. |
| `POST /v1/systemone/batch` | `{"requests": [<a systemone body>, ...]}`, 64 at most, answered in order: `{"model", "responses": [...], "usage"}`. A refused request has its `error` object in its place; the others still run. |
| `POST /v1/tokens` | A systemone body in; its token count (media included), forward passes and media sizes out, without running the model. Validates exactly as `/v1/systemone` does. |
| `GET /v1/capabilities` | What this server takes: the model, family and backend, the question types, whether media is served (and if not, why), the limits, the endpoints. |
| `GET /v1/models`, `GET /health`, `GET /healthz` | The model's name; liveness. |

Question types: every family serves `noul`, `choice` and `score`. `d1` also serves a choice of several, a `number` estimated on a
`range` and, with a picture, `box` and `boxes`; `sensenova` has boxes and time spans of its own (`multimodal.md`). Not served: the reads from the state (`text`,
`date`, `number` without a range).

## Pictures and video

Every model here whose release has a vision tower reads pictures: `d1`, `lfm2`, `d3`, `pplx`, `intern`, `h2o`, `sensenova`, `decider` and
`strands`. `d1`, `d3` and `sensenova` read video too. `decider4b`, `nemotron` and `laya` are text models. `multimodal.md` has each one's limits and checks.

    gds serve --model <file.d1q.safetensors> --vision d1-2b.vision.safetensors \
              --release <release folder> --listen <addr:port> --backend cpu \
              [--media-dir <folder>] [--ffmpeg <path to ffmpeg>]

    POST /v1/systemone
    {
      "state": "A shelf in the store room.",
      "media": [
        "data:image/png;base64,iVBORw0...",
        {"type": "image", "path": "shelf/cam3.png"},
        {"type": "video", "fps": 30, "frames": ["data:image/png;base64,...", "..."]},
        {"type": "video", "data": "data:video/mp4;base64,AAAAIGZ0eXA..."}
      ],
      "questions": {
        "damaged": {"type": "noul", "instructions": "Is any box damaged?"},
        "red_one": {"type": "box", "instructions": "The red box."},
        "all": {"type": "boxes", "instructions": "Every box.", "max": 4}
      }
    }

    "red_one": {"type": "box", "box": {"top": 0.212, "bottom": 0.538, "left": 0.1, "right": 0.42},
                "found": 0.97, "confidence": 0.81}

- The vision weights are the release's own, copied byte for byte by `calib/vision_pack.py <release folder> <out>` into a file every build
  of the model shares (`--vision`), or into a copy of a model file (`--into`). Nothing in them is quantized. Our repositories include the file.
- Pictures are PNG or JPEG, inline as a `data:` URL or base64. **gds never fetches a URL**: any other scheme is HTTP 400. `{"path": ...}`
  is taken only with `--media-dir`, and only for files under that folder.
- A video is its frames with their `fps`, or, with `--ffmpeg`, a file (MP4 / MOV, WebM / Matroska; H.264, HEVC, VP8, VP9, AV1, MPEG-4). gds
  links no video decoder: it runs the FFmpeg you name as a separate, short-lived process that may open that one file and nothing
  else, and has only the frames the model samples decoded.
- Limits (HTTP 400 beyond them): `--max-media` 8 items, `--max-frames` 64, `--max-media-bytes` 16 MiB a picture, `--max-image-pixels` 40 M,
  `--max-video-bytes` 32 MiB, `--max-video-seconds` 300, `--video-timeout` 60 s, and `--max-tokens` for the whole sequence, picture tokens included.

## Audio

For d1-Omni-2B only: `{"type": "audio", "data": ...}` in `media`, or as a question's `instructions` (a question asked aloud). WAV, or with `--ffmpeg`
MP3, FLAC, Ogg, AAC, M4A and WebM; at most `--max-audio-seconds` 300 and `--max-audio-bytes` 32 MiB. The weights are a file of
their own (`calib/audio_pack.py`, `--audio`). It runs on the CPU, SYCL, HIP, CUDA and Vulkan backends; on Metal only a small random model has. `d1-omni.md` has the
figures: audio changes more decisions than our limit, and accuracy on real speech is unmeasured.
