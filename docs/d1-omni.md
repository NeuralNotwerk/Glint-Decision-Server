# The `d1` family: LiquidAI/d1-Omni-2B

d1-Omni-2B is d1-2B's sibling with ears: the same LFM3 trunk, vision tower,
prompt and read-out, trained again from LFM3-Omni-2B, with an audio encoder
beside them. `gds` serves it in the existing `d1` family for text, pictures
and video. **Audio is not served**: a request that carries any is refused.

Read this first: the release's own card says "Without audio, use d1-2B: it is
stronger on text and single boxes, reports missing values more often, and is
better calibrated", and its benchmark table agrees on nearly every row (text
board 61.8 against 63.2, picture average 67.7 against 70.2). Until `gds` has
the audio encoder, this build is a second choice to d1-2B for everything
`gds` serves. Its reason to exist here is that the audio part can be added to
it.

Release: `LiquidAI/d1-Omni-2B`, revision
`a0b7ef8eb06a45718a171cf08ac774a5d34432b8`, bfloat16, one file of 4.33 GB.

## Licence

LFM Open License v1.0 (`LICENSE`, byte for byte the file of d1-2B). The card's
metadata labels it `license: other`, `license_name: lfm1.0`.

- Quantizing and redistributing are allowed: section 2 grants the right to
  "reproduce, prepare Derivative Works of, publicly display, publicly perform,
  sublicense, and distribute the Work and such Derivative Works in Source or
  Object form".
- What a converted file must carry (section 4): a copy of the licence;
  "prominent notices stating that You changed the files"; the copyright,
  patent, trademark and attribution notices of the source; the contents of a
  `NOTICE` file if there is one (this release has none).
- The limit (section 5): "The rights granted under this License for Commercial
  Use are conditioned upon You or Your Legal Entity not exceeding the
  Threshold", which is "annual revenue of 10 million United States dollars
  ($10,000,000) or more". Above it no commercial use is licensed, of the
  release or of a build made from it. A qualified non-profit's non-commercial
  or research use is exempt.
- No right to the licensor's names or marks beyond saying where the work comes
  from (section 7). Patent litigation over the work ends the patent grant
  (section 3), and breaking any term ends the licence (section 11).

It is not an open-source licence in the OSI sense, and a card for a converted
file has to say so. The base model named by the card is
`LiquidAI/LFM3-Omni-2B`; its licence was not read.

## What was compared with d1-2B, and every difference

The two release folders, file by file; the tensors by name, shape, type and
bytes.

| Part | Finding |
|---|---|
| Language model | the same 286 tensor names, shapes and type; every one has other values. `text_config` is equal |
| Vision tower and projector | the same 138 names (132 and 6), shapes and type; every one has other values. `vision_config` and the projector fields are equal; the tower's code is the same file |
| Audio | 241 more tensors: `audio_encoder` 170, `audio_projector` 6, `codebook_embedding` 1, `depth_decoder` 64 (the last two are the base model's speech output, which the release's decision code does not use either) |
| Prompt code | `prompt.py`, `runner.py`, `attention.py`, `api.py`, `media.py`, `box.py`, `grid.py`, `slots.py`, `pointer.py`, `parsing.py`: identical. `lfm3.py` differs in one word of a comment |
| `d1_*` settings | equal (`set` attention, 16 questions a set, code scheme 2, number tokens, 1,638,400 pixels) |
| Tokenizer | equal but for two more special tokens, `<\|audio\|>` (125031) and `<\|audio_out\|>` (125032). Caller text holding them is broken up like any special token, so such a text has other tokens than on d1-2B |
| Calibration | every table differs. The default temperature is 3.383 (d1-2B: 1.337). It is read from the release folder: **serve a file with its own release's folder** |
| Picture processor | the upper pixel bound is 2,097,152 (d1-2B: 16,777,216). The cap of 1,638,400 comes first, so no picture reaches either |
| Video processor | at most 384 sampled frames (d1-2B: 768) |
| Video times | a pair's time is `(i + j) / (2 fps)`; d1-2B's processor computes `(i / fps + j / fps) / 2`. The two print another tenth of a second now and then: 9 of 200 random clips got another prompt (this difference and the frame limit together) |
| Architecture name | `lfm3_omni` (d1-2B: `lfm3_vl`) |
| Chat template | differs. The decision prompt does not use it, except for a picture's or video's markers, which are the same |

So the graph, the prompt and the read-out needed no change. `gds` needed: the
architecture's name, the omni arithmetic for a pair's time
(`Processor::omni_times`), and an honest refusal of audio.

## Audio is refused

The release takes audio in two places: as an item of `media`, and as a
question's `instructions`. Both are HTTP 400 (`invalid_request_error`) here,
and so is audio under any other name a caller may try: an item of type
`audio`, `audio_url` or `input_audio`, or holding such a key, or a
`data:audio/...` URL, in `media`, `images` or `videos`; or a top-level
`audio`, `audios`, `audio_url`, `input_audio` or `sampling_rate`. The message
names the place:

    media[1]: audio is not served by gds; send text, pictures or video

This is said before anything else about the media, so a server without vision
weights gives the same reason. Before this work a top-level `audio` key was
ignored without a word. The check is in `src/media/`, so it holds for every
family.

The sound track of a video file is not read. The release does not read it
either: its processor's `use_audio_in_video` is off and its API has no way to
turn it on. `GET /v1/capabilities` reports `"audio": false` under `media`.

## Files

    python3 calib/vision_pack.py <release folder> d1-omni-2b.vision.safetensors
    gds serve --model d1-omni-2b-w8a8.d1q.safetensors --vision d1-omni-2b.vision.safetensors --release <release folder> ...

`vision_pack.py` copies the 138 vision tensors and names the audio parts it
leaves out. d1-2B's and d1-Omni-2B's vision files have the same names and
shapes, so the wrong one would load and give wrong features: `gds` now refuses
a vision file whose manifest names another architecture.

## Conversion

The `d1` scripts in `calib/` (`d1q.py`, `calibrate.py`, `build.py`, `pack.py`,
`golden.py`, `evalq.py`, `ref.py`, `selftest.py`) take the release from the
environment; without it they are d1-2B's, as before.

    export D1_REPO=LiquidAI/d1-Omni-2B D1_REV=a0b7ef8eb06a45718a171cf08ac774a5d34432b8
    export D1_WORK=<folder with calib.jsonl, dev.jsonl, configs_final.json; stats/ builds/ out/>
    python3 calib/ref.py THREADS $D1_WORK/eval.jsonl $D1_WORK/out/eval.fp32.jsonl
    python3 calib/calibrate.py THREADS $D1_WORK/calib.jsonl
    python3 calib/build.py THREADS 8 8
    python3 calib/pack.py $D1_WORK/configs_final.json w8a8
    python3 calib/golden.py w8a8 INDEX_IN_DEV
    python3 calib/evalq.py THREADS $D1_WORK/eval.jsonl $D1_WORK/configs_final.json

d1-2B's statistics and codes cannot be reused: every weight differs. Its
request sets can, since the prompts are the same tokens.

## The fixture

`calib/tiny.py <release folder> <out folder>` writes a random model in the
release's layout (language model of 5 layers and width 256 with every layer
type, a vision tower of 3 layers, small audio parts so that packing has to
leave them out), and `calib/tiny_requests.py` its request sets. With
`D1_REPO=<out folder>` every command above runs in minutes. Both work for
d1-2B's release too.

## Results so far (CPU backend only)

| Check | Result |
|---|---|
| Tokens against the release's code, text requests | 504 of 504 and 639 of 639 real requests identical, and 22 of 22 synthetic corner cases, integers beyond 64 bits, infinities and combining marks included (d1-2B: the same) |
| Tokens, pixels and markers, requests with media | 76 requests, and 206 synthetic clips of random rate and length: no difference |
| Vision features of the real tower against the release in float32 | 63 requests with media; relative error at worst 1.9e-5 (held to 1e-3) |
| Fixture, integer sums at the `stages`, `blocks` and `graph` levels | 31 of 31 exact at each, for `w8a8` and `w4a4` |
| Fixture, answers of the three levels | equal, on 24 text requests (`w8a8` and `mixB`) and 15 with media |
| Fixture, answers of `gds` against the Python simulation, 313 answers | `w8a8` mean 0.0019, max 0.0077. `mixB` mean 0.0095, max 0.038, 10 decisions changed, and `w4a4` mean 0.0111, max 0.066, 13 changed: both fail the 1.5% hold |
| The same simulation against itself, its embeddings and norms disturbed by 1e-7 / 1e-6 of their size | `mixB` mean 0.0094 / 0.0101, 6 / 6 decisions changed; `w4a4` 0.0080 / 0.0158, 8 / 16 changed. So the 4-bit fixtures of this random model move by float noise as much as `gds` does; they prove the integer sums, not the answers |
| Real model, smoke build of 8 calibration requests | 142 of 142 sums exact at each level; `gds` against the simulation at mean 0.0028 over 10 requests |

The smoke build only proves that the scripts and `gds` run the real model. Its
answers are far from the float model's (mean 0.14, on 10 requests) because 8
requests cannot calibrate it: with float weights and 8-bit activations the
same requests are within 0.0038. It was deleted.

## Not yet done

- **No calibrated file exists.** The full calibration, the build, and its
  answers against the float model on the evaluation set are all to do, so
  nothing is known yet about the accuracy of an integer d1-Omni-2B.
- No answers with media were compared on the real model: only the tower's
  features were. The release's float answers for 67 such requests were made
  for that comparison.
- On cards only the small random model has run (2026-12-26, SYCL, HIP, CUDA and
  Vulkan on three cards): 31 of 31 products exact at `w8a8`, and at `w4a4` where
  the backend has the pair; answers mean 0.0032 to 0.0033 from the simulation at `w8a8`.
- No speed was measured.
- Audio: the encoder, its projector, its feature extractor and spoken
  questions. The encoder has not been studied beyond its tensor names.
- `text`, `number` without a range, and `date` questions, as for d1-2B.
