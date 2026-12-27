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

One process holds one model; two models are two processes. One request runs on the device at a time; there is no scheduling by length, and one whose caller has
gone is dropped, also between device calls.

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
