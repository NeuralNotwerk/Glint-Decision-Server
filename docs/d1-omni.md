# The `d1` family: LiquidAI/d1-Omni-2B

d1-Omni-2B is d1-2B's sibling with ears: the same LFM3 trunk, vision tower,
prompt and read-out, trained again from LFM3-Omni-2B, with an audio encoder
beside them. `gds` serves it in the existing `d1` family for text, pictures,
video and audio, spoken questions included. The calibrated 8-bit build is
published, with its vision and audio files, as
[NeuralNotwerk/d1-Omni-2B-Glint-d1q](https://huggingface.co/NeuralNotwerk/d1-Omni-2B-Glint-d1q).

Read this first: the release's own card says "Without audio, use d1-2B: it is
stronger on text and single boxes, reports missing values more often, and is
better calibrated", and its benchmark table agrees on nearly every row (text
board 61.8 against 63.2, picture average 67.7 against 70.2). So this model is
for requests with audio; d1-2B stays the choice for the rest.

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
(`Processor::omni_times`), and the audio path below.

## Audio: what it takes

Read from the release's own code (`media.py`, `runner.py`, `prompt.py`,
`feature_extraction_lfm3_omni.py`, `processing_lfm3_omni.py`,
`modeling_lfm3_omni.py`, `lfm3.py`) and transformers 5.19's `lfm2` before
anything was written.

### The path, end to end

1. **Reading.** A clip is 16-bit PCM WAV (`int16 / 32768`), a NumPy file, or a
   decoded waveform with its rate; other formats go to transformers'
   `load_audio` (torchcodec or librosa). Channels are averaged in float32.
2. **Resampling** to 16 kHz by the release's own function: a Hann-windowed
   sinc over 6 zero crossings, cut at 0.99 of the lower Nyquist, one filter an
   output phase (torchaudio's default, written out). A stock resampler would
   give other samples, so this is reproduced and not taken from a library.
3. **Log-mel.** The clip is padded on the right to whole windows (at least 400
   samples, then a multiple of 160 more; no centring). Window: periodic Hann,
   400. Transform 400, hop 160: 100 frames a second. Power, 128 Slaney-scaled,
   Slaney-normalised mel bands from 0 to 8 kHz, `max(log10, -12)`,
   `(x + 4) / 4`. No per-clip normalisation.
4. **Downsampler.** The mel plane as a picture of one channel: three 3 x 3
   convolutions of stride 2 and padding 1 (the first from 1 to 256 channels,
   the other two depthwise, each followed by a 1 x 1 convolution), SiLU after
   each pair, then the 16 x 256 values of a time step through one linear to
   768. Eight frames become one token: 12.5 tokens a second.
5. **Encoder.** 17 LFM2 layers of width 768, pre-norm: 10 gated causal
   convolutions of length 3 and 7 attention layers (8 heads, 4 key/value heads
   of 96, RMS-normalised Q and K, rotary with theta 1e6), each with a SwiGLU of
   1,792; RMS norm at the end. Attention is causal within a window of 32
   tokens, so nothing needs memory beyond the clip's length.
6. **Projector.** LayerNorm, linear to 2,048, exact GELU, linear.
7. **In the prompt.** `<|vision_start|>`, one `<|audio|>` a token,
   `<|vision_end|>`: at the head of the user turn, in order with the pictures
   and videos, for a clip in `media`; in the place of the question's text for a
   spoken question. The features replace the placeholders' embedding rows, as
   a picture's do. The language model and the read-out do not change.

**Spoken questions**: yes. Any question's `instructions` may be a clip, beside
audio, pictures or text in the state. **Length**: the release sets none; the
prompt does (128,000 positions; 5 minutes are 3,750 tokens). The card warns
that long spoken passages lose much of their accuracy.

**Speech output** is out of scope and its tensors stay out of every file:
`<|audio_out|>` stands for speech frames the model wrote or is given as codes,
`codebook_embedding` (1 tensor) embeds those codes, and `depth_decoder` (64)
predicts them. The decision code uses none of the three. So 176 of the 241
audio tensors are needed: `audio_encoder` 170 and `audio_projector` 6.

### Libraries

Looked up on crates.io on 2026-12-27:

| Crate | Licence | Downloads (all, last 90 days) | For | Needed |
|---|---|---|---|---|
| `rustfft` 6.4.1 | MIT OR Apache-2.0 | 45.7 M, 15.9 M | the transform (brings 6 crates) | no: one fixed size of 400, 40 lines |
| `realfft` 3.5.1 | MIT | 25.4 M, 8.0 M | the same, real input | no |
| `hound` 3.5.1 | Apache-2.0 | 27.6 M, 8.2 M | WAV; last release 2023 | no: a WAV header is a short list of chunks |
| `rubato` 5.1.1 | MIT OR Apache-2.0 | 20.0 M, 8.1 M | resampling | no: it would not give the release's samples |
| `symphonia` 0.6.1 | **MPL-2.0** | 29.2 M, 14.3 M | MP3, FLAC, AAC, Ogg | no: not a permissive licence, and `--ffmpeg` already decodes them in a process that is not the server |

**No new crate.** The mel filterbank, the transform, the resampler and the
WAV reader are written here, each held to the release's numbers.

### Backend operations

| Step | Operation | |
|---|---|---|
| first convolution | `glint_linear_bias` over the nine values under the kernel, which the host lays out | there |
| depthwise strided convolutions | `glint_conv2d_depthwise` | **new** (operation bit 19) |
| SiLU | `glint_silu` | **new** (operation bit 20) |
| 1 x 1 convolutions, both projector linears, `lin_out` | `glint_linear_bias` | there |
| 16 bands of a time step into one row | `glint_merge_rows` | there |
| norms, linears, SwiGLU, adds, LayerNorm, GELU, scatter | as for pictures | there |
| causal gated convolution | `glint_conv_gate`, on float32 buffers | the operation is there, the **float32 form is new** (feature bit 10) |
| rotary embedding, Q and K norms | `glint_attention_prepare`, on float32 buffers | the same bit |
| windowed causal attention | `glint_attention` with `GLINT_MASK_WINDOW`, on float32 buffers | the same bit |

No new block kind, mask kind or feature level, and nothing integer.

### Decision

Within the rule set for this work (at most about four permissively licensed
crates and a few operations of the kind the vision path added): no crate, two
operations, and one flag for three existing operations in float32. So audio
is implemented.

## Audio in a request

Served when the server has the model's audio weights (`--audio`, below) and
its backend the operations above. The release takes audio in two places, and
so does `gds`:

    "media": [{"type": "audio", "data": "data:audio/wav;base64,UklGR..."}]
    "questions": {"asked": {"type": "noul", "instructions": {"type": "audio", "data": "..."}}}

- **Forms of a clip**: a `data:audio/...` URL; an object with `data`,
  `data_base64`, `base64`, `url` or `audio` (a data URL or bare base64);
  OpenAI's `{"type": "input_audio", "input_audio": {"data", "format"}}` and
  `{"type": "audio_url", "audio_url": {"url": "data:..."}}`; or `path`, a
  file under `--media-dir`. A list `audios` stands beside `images` and
  `videos`. A URL is refused: `gds` fetches nothing. So are a waveform's
  numbers in JSON.
- **Formats**, told by the bytes and not by the label: WAV (PCM of 8, 16, 24
  or 32 bits, float of 32; 1 to 8 channels; 1 to 192 kHz) is read in the
  server. MP3, FLAC, Ogg, AAC, MP4 / M4A and WebM / Matroska need `--ffmpeg`
  and are decoded by that program in a process of its own, under the rules
  of a video file (`docs/multimodal.md`, section 3.6).
- **Limits** (HTTP 400): `--max-audio-seconds` 300, `--max-audio-bytes` 32 MiB,
  the shared `--max-media` and `--video-timeout`, and `--max-tokens`: a second
  is 12.5 tokens, so 300 seconds are 3,750.
- `GET /v1/capabilities` has them under `media.audio`, and `POST /v1/tokens`
  gives each clip's frames, tokens and, for a spoken question, its question.
- Audio needs no vision weights, and pictures need no audio weights.
- **Refused by name**: audio on a server without the weights or on a backend
  without the operations; a top-level `audio`, `audio_url`, `input_audio` or
  `sampling_rate`; audio for d1-2B and every other family.

The sound track of a video file is not read. The release does not read it
either: its processor's `use_audio_in_video` is off and its API has no way to
turn it on.

## Files

    python3 calib/vision_pack.py <release folder> d1-omni-2b.vision.safetensors
    python3 calib/audio_pack.py <release folder> d1-omni-2b.audio.safetensors
    gds serve --model d1-omni-2b-w8a8.d1q.safetensors --vision d1-omni-2b.vision.safetensors \
              --audio d1-omni-2b.audio.safetensors --release <release folder> ...

`vision_pack.py` copies the 138 vision tensors, `audio_pack.py` the 176 of the
audio encoder and its projector (115 M values, 231 MB), each in the release's
own bytes and read back against it; each names the parts it leaves out, the 65
tensors of the speech output among them. Nothing in either is quantized. Both
take `--into <model file>` to write a model file with the section inside.
d1-2B's and d1-Omni-2B's vision files have the same names and
shapes, so the wrong one would load and give wrong features: `gds` refuses a
vision or audio file whose manifest names another architecture, and an audio
file for a model that has no audio encoder.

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

## The calibrated 8-bit build

Made 2026-12-27 on a CPU (16 threads) with the commands above. Compared with
the release in float32; the requests are real ones held out from calibration
unless named otherwise. Backend: CPU. "Changed" is a `noul` that crosses 0.5
or another option or level picked.

| Step | Result |
|---|---|
| Calibration | 249 text requests, 323,317 tokens, 3,196 s |
| Solve | 142 matrices, every one by GPTQ, 1,024 s |
| Integer sums, real golden request | 142 of 142 exact at the `stages`, `blocks` and `graph` levels |
| Speed, 16 threads of a busy EPYC 7532 | 145 tokens a second (219,871 tokens in 1,520 s) |

| Compared | Answers | Mean | p99 | Largest | Changed |
|---|---|---|---|---|---|
| `gds`, text, 86 requests | 262 | 0.0065 | 0.036 | 0.041 | 2 (0.8%) |
| the Python simulation, 131 of those answers | 131 | 0.0058 | 0.033 | 0.044 | 3 (2.3%) |
| `gds` against the simulation | 131 | 0.0063 | 0.032 | 0.034 | 1 (0.8%) |
| `score`, 40 invented requests | 120 | 0.0076 | 0.023 | 0.024 | 1 (0.8%) |
| `choice` of 11 to 23 options, 30 invented requests | 60 | 0.0074 | 0.029 | 0.029 | 0 |
| pictures and video, 43 requests | 344 | 0.0050 | 0.027 | 0.044 | 2 (0.6%) |
| boxes, estimates, several choices, 23 requests | 171 | 0.0037 | 0.043 | 0.059 | 2 (1.2%) |
| **audio, 50 requests** | 165 | 0.0091 | 0.033 | 0.033 | **3 (1.8%)** |

Text and pictures are inside the family's holds (mean 0.01, 1.5% changed).
**Audio is not, by one answer**: 1.5% of 165 is two. The three were close in
the float model: a `noul` at 0.4999 (here 0.514), and two `score` answers with
a cumulative probability of 0.496 and 0.475 at the median (here 0.523 and
0.505; the boundary is 0.5). The float model with `gds`'s audio features
changed none, so the shift is the integer language model's, not the encoder's.
Audio's mean is 1.4 times the text's and its largest difference is smaller.
The set is too small to tell 1.8% from 1.5%, and is mostly tones and noise. So
the build is usable for audio, with that stated; calibrating on real speech,
which this work had none of, is the first thing to try if it matters.

### On the cards

2026-12-27, one request at a time, float16 between the integer products. Golden:
142 of 142 products bit-exact on every backend and card at the stages and blocks
levels, and at the graph level on CUDA and Vulkan (SYCL and HIP have none).

| Run, held-out requests (262 answers) against float32 | Mean | 99th percentile | Largest | Decisions changed | Tokens a second |
|---|---|---|---|---|---|
| Arc Pro B70, SYCL | 0.0059 | 0.033 | 0.045 | 1 (0.4%) | 12,709 |
| Arc Pro B70, Vulkan | 0.0060 | 0.042 | 0.045 | 3 (1.1%) | 8,656 |
| Radeon R9700, HIP | 0.0056 | 0.028 | 0.035 | 2 (0.8%) | 29,316 |
| Radeon R9700, Vulkan | 0.0062 | 0.044 | 0.054 | 6 (2.3%) | 12,709 |
| RTX 4090, CUDA | 0.0058 | 0.029 | 0.041 | 1 (0.4%) | 24,985 |
| RTX 4090, Vulkan | 0.0057 | 0.032 | 0.034 | 5 (1.9%) | 8,902 |

| Over the six runs | Mean | Largest | Decisions changed |
|---|---|---|---|
| `score`, 40 invented requests, 120 answers | 0.0075 to 0.0085 | 0.025 to 0.035 | 1 to 2 |
| `choice` of 11 to 23 options, 60 answers | 0.0062 to 0.0072 | 0.017 to 0.037 | 0 to 0 |
| the held-out answers against the CPU backend's | 0.0065 to 0.0073 | 0.041 to 0.063 | 1 to 4 |

**Audio and pictures on the cards** (the first run of the audio operations on
any card, SYCL's first run at all). `backend_conformance` passes 24 of 24 on each
of the six pairs, and on Vulkan also with `float=32`. 43 of the 51 audio
requests ran: seven compressed clips need `--ffmpeg`, which the test containers
lack, and one is a refusal the release makes too.

| Run | Encoder, 458 s of sound | Worst relative error | Audio: mean, largest, changed of 144 | Pictures: mean, largest, changed of 344 | Boxes and estimates: mean, largest, changed of 171 |
|---|---|---|---|---|---|
| Arc Pro B70, SYCL | 0.9 s | 4.7e-06 | 0.0089, 0.033, 3 | 0.0052, 0.034, 2 | 0.0037, 0.059, 1 |
| Arc Pro B70, Vulkan | 1.5 s | 5.5e-06 | 0.0095, 0.045, 4 | 0.0049, 0.031, 2 | 0.0039, 0.042, 1 |
| Radeon R9700, HIP | 1.7 s | 5.5e-06 | 0.0087, 0.035, 5 | 0.0046, 0.031, 1 | 0.0038, 0.043, 2 |
| Radeon R9700, Vulkan | 2.0 s | 5.6e-06 | 0.0095, 0.033, 5 | 0.0053, 0.036, 0 | 0.0037, 0.034, 2 |
| RTX 4090, CUDA | 1.0 s | 5.5e-06 | 0.0084, 0.039, 2 | 0.0050, 0.025, 3 | 0.0034, 0.044, 3 |
| RTX 4090, Vulkan | 1.3 s | 5.9e-06 | 0.0094, 0.039, 4 | 0.0045, 0.028, 0 | 0.0038, 0.043, 1 |

- The encoder's reference is the release's on the same mel frames (held to
  1e-3). 458 seconds of sound take 0.9 to 2.0 s on a card, 12.1 s on 14 CPU threads.
- Device memory with model and audio encoder loaded and running, GiB: Arc Pro B70, SYCL 3.0, Arc Pro B70, Vulkan 2.4, Radeon R9700, HIP 2.9, Radeon R9700, Vulkan 2.4, RTX 4090, CUDA 3.0, RTX 4090, Vulkan 2.5.
- **Audio changes 2 to 5 of 144 decisions, over the 1.5% hold on most runs.** All
  of them, over all seven runs, are the same seven questions, each within 0.026
  of its boundary in the float model. No clear answer changed. Mean and largest
  difference are inside the holds everywhere.
- The small random model with audio, pictures and video answers alike at every
  level a backend has.

## Checks on the CPU backend, before the build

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

### Audio

On the CPU backend, 51 requests with 59 clips made by `calib/audio_requests.py`:
silence, tones, sweeps, noise, one sample, 5 ms, 300 s, stereo, 8 to 96 kHz,
WAV of 8, 16, 24 and 32 bits and float, seven compressed formats, two short
recordings of real speech (whole, cut, at 8 kHz), spoken questions, 20
questions in one request.

| Check | Result |
|---|---|
| Tokens and answer positions against the release | 11,215 and 166: equal |
| Mel frames against the release's extractor | 5.7 M values, largest difference 1.1e-4 (held to 1e-3). 203,355 more lie over nine decades of power below their clip's loudest value, where the release's float32 transform returns its own rounding noise; they are counted and not judged (largest difference 0.047) |
| The same against the release's extractor redone in float64 (9 clips) | within 3.3e-6; the release's float32 is up to 3.9e-5 from it |
| Encoder and projector against the release's in float32, **on the same mel frames** | relative error mean 2.2e-6, worst 4.5e-6 (held to 1e-3) |
| Encoder and projector, each side on its own mel frames | 45 of 50 requests within 1e-3; five pure tones at 1.5e-3 to 1.1e-2. That is the reference's rounding noise in the empty bands of a tone: the release's own features move by up to 2.8e-2 when its extractor runs in float64 |
| Answers of the release's float model with `gds`'s features in place of its own | 165 answers, no decision changed; largest difference in any number 3.7e-3, on a tone |
| Fixture, answers of `gds` against the float model, audio alone and mixed with pictures, video and a box | 177 answers, mean 0.0046, largest 0.028 (its text: 0.0041; its video: 0.0049); 5 decisions changed, 2.8% where 1.5% is the hold, the four that were looked at within 0.004 of a tie |
| Fixture, the `stages`, `blocks` and `graph` levels, and the audio section inside the model file | equal answers |
| Vulkan backend on a software device (Mesa's llvmpipe; no card) | conformance 24 of 24 in float16 and in float32; the real encoder on 41 requests of clips up to 17 s: mean 2.8e-6, worst 6.2e-6 |

A clip's mel frames are compared twice for a reason: the logarithm turns
rounding noise in an empty band into visible differences, so a comparison of
features from the two extractors measures the reference's transform as much as
the encoder. `gds vision --out` writes the frames `gds` made, and
`calib/audio_encoder_ref.py` runs the release's encoder on those.

The encoder does about 240 tokens (19 seconds of sound) a second on 8 threads
of a busy machine. The cards take 0.9 to 2.0 seconds for 458 seconds of sound
("On the cards").

## Not yet done

- Compressed sound formats were decoded on the CPU backend's runs only.
- Calibration has only text requests, and the audio answers sit one decision
  over the family's hold (above). No audio was added to calibration.
- No equalised or 4-bit build was made.
- Accuracy on speech was not measured: two short recordings prove arithmetic,
  not hearing.
- Audio features are made again for every request; nothing is cached.
- Float WAV of 64 bits, A-law and mu-law WAV, and NumPy files (which the
  release reads from a path) are not taken.
- `text`, `number` without a range, and `date` questions, as for d1-2B.

## Builds: d1-Omni-2B

Written by `scripts/builds_matrix.py` from `docs/results/d1-omni-2b.json`; what the words mean: `docs/builds-matrix.md`.

<!-- builds:d1-omni-2b -->
Evaluated on 86 held-out real requests, 262 answers. Differences of a cell are against the release in float32: mean / 99th percentile / largest, decisions changed.

| Build | CPU | SYCL (Intel) | HIP (AMD) | CUDA (NVIDIA, to Ada) | CUDA, Blackwell | Vulkan, Intel | Vulkan, AMD | Vulkan, NVIDIA | Metal (Apple) | Rockchip (RK3588, NPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| **w8a8** | **correct, slow** (EPYC 7532, 16 threads); 0.0065 / 0.036 / 0.041, 2 changed; 145 tokens/s | **runs cleanly** (Arc Pro B70); 0.0059 / 0.033 / 0.045, 1 changed; 12,709 tokens/s | **runs cleanly** (Radeon AI PRO R9700); 0.0056 / 0.028 / 0.035, 2 changed; 29,316 tokens/s | **runs cleanly** (RTX 4090); 0.0058 / 0.029 / 0.041, 1 changed; 24,985 tokens/s | native, untested by us | **runs cleanly** (Arc Pro B70); 0.0060 / 0.042 / 0.045, 3 changed; 8,656 tokens/s | **outside limits** (Radeon AI PRO R9700); 0.0062 / 0.044 / 0.054, 6 changed; 12,709 tokens/s | **runs cleanly** (RTX 4090); 0.0057 / 0.032 / 0.034, 5 changed; 8,902 tokens/s | built; no real model has run on Metal yet | built, not run here |
| w8a8e (equalised) | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel proven on tiny models) | not built |
| **w4a8** | runs, accuracy not judged (EPYC 7532); 142 of 142 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0251 / 0.177 / 0.213, 9 changed | built, not run here | built, not run here | widened to int8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4, critical sections int8** | runs, accuracy not judged (EPYC 7532); 142 of 142 products of a golden request right, stage by stage, in whole blocks and as a graph | **runs cleanly** (Arc Pro B70); 0.0098 / 0.046 / 0.068, 4 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **int4-all** | runs, accuracy not judged (EPYC 7532); 142 of 142 products of a golden request right, stage by stage, in whole blocks and as a graph | **outside limits** (Arc Pro B70); 0.0786 / 0.514 / 0.615, 20 changed | built, not run here | built, not run here | no instruction: two int8 products, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 124 answers of the 33 shortest requests against float32: 0.0153 mean, 0.162 largest, 4 changed (the Arc Pro B60 on the same answers: 0.0193 mean, 0.096 largest, 4 changed; CPU against card: 0.0231 mean, 0.105 largest, 4 changed) | **outside limits** (Arc Pro B60); 0.0160 / 0.087 / 0.102, 5 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 124 answers of the 33 shortest requests against float32: 0.0164 mean, 0.078 largest, 4 changed (the Arc Pro B70 on the same answers: 0.0184 mean, 0.084 largest, 3 changed; CPU against card: 0.0172 mean, 0.115 largest, 3 changed) | **outside limits** (Arc Pro B70); 0.0150 / 0.083 / 0.087, 5 changed | built, not run here | built, not run here | native; ours folds the scales into FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4, critical sections fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 124 answers of the 33 shortest requests against float32: 0.0180 mean, 0.207 largest, 6 changed (the Arc Pro B60 on the same answers: 0.0184 mean, 0.110 largest, 2 changed; CPU against card: 0.0219 mean, 0.194 largest, 4 changed) | **outside limits** (Arc Pro B60); 0.0171 / 0.103 / 0.173, 5 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **mxfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 124 answers of the 33 shortest requests against float32: 0.0253 mean, 0.126 largest, 6 changed (the Arc Pro B60 on the same answers: 0.0260 mean, 0.141 largest, 6 changed; CPU against card: 0.0201 mean, 0.108 largest, 4 changed) | **outside limits** (Arc Pro B60); 0.0244 / 0.137 / 0.149, 8 changed | built, not run here | built, not run here | native; ours goes to native FP8, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| mxfp4-all | not built | not built | not built | not built | not built (kernel untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
| **nvfp4, critical sections fp8 (nvfp4 is native on NVIDIA Blackwell only)** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 124 answers of the 33 shortest requests against float32: 0.0168 mean, 0.181 largest, 4 changed (the Arc Pro B60 on the same answers: 0.0205 mean, 0.094 largest, 4 changed; CPU against card: 0.0234 mean, 0.121 largest, 2 changed) | **outside limits** (Arc Pro B60); 0.0175 / 0.086 / 0.094, 4 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| **nvfp4 in every feed-forward matrix, attention fp8** | runs, accuracy not judged (EPYC 7532, 8 threads of a busy host); every product of a golden request right; 124 answers of the 33 shortest requests against float32: 0.0351 mean, 0.134 largest, 4 changed (the Arc Pro B60 on the same answers: 0.0427 mean, 0.230 largest, 8 changed; CPU against card: 0.0468 mean, 0.333 largest, 8 changed) | **outside limits** (Arc Pro B60); 0.0377 / 0.230 / 0.422, 15 changed | built, not run here | built, not run here | native, untested by us | built, not run here | built, not run here | built, not run here | built; no real model has run on Metal yet | built, not run here |
| nvfp4-all, weights and activations (native on NVIDIA Blackwell only) | not built | not built | not built | not built | not built (kernel native, untested by us) | not built | not built | not built | not built (kernel written, never run on a Mac) | not built |
<!-- /builds:d1-omni-2b -->
