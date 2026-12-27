# Backlog: quantizing the vision and audio towers

**State.** Every vision tower, projector and audio encoder Glint serves is float: an unmodified
copy of the release's tensors, run on the device backend in float. Only the language trunk is
quantized. This stays so for now. The acceptance rule's number formats apply to the trunk; a
tower in each format is this backlog.

**Why it matters.** With pictures the float tower is most of the time. Over d1-2B's set of
requests with media (`docs/multimodal.md`, the per-backend table in section 9), the tower took
9.9 of 10.9 s on SYCL, 10.2 of 12.0 s on HIP and 5.2 of 7.0 s on CUDA. An 8-bit integer tower
would use the same matrix hardware as the trunk.

**What blocks it: calibration material.** A tower is calibrated the same way as a trunk, by
solving codes and scales against measured activation statistics, never by rounding. That needs
inputs that look like what the tower will see, and none of the following exists yet.

## Material to collect

Nothing here may come from private traffic that cannot be shared in aggregate, and nothing
collected is committed to this repository. Record for each set: source, licence, count, and how it
was sampled.

### Pictures

- [ ] Real photographs across what decision requests carry: scenes, people at a distance, objects,
      indoor and outdoor, low light, motion blur. Today's picture set is one photograph with
      variants plus synthetic images.
- [ ] Screenshots and user-interface captures: dense text, tables, dashboards, dark and light
      themes.
- [ ] Documents and scans: printed pages, forms, receipts, handwriting, skewed and low-resolution
      scans.
- [ ] Charts, diagrams, maps and drawings.
- [ ] The size and shape range each processor handles: tiny images, very wide and very tall ones,
      and sizes that exercise every tiling and resize path (d1-3B tiles; the Qwen3.5 tower
      resizes to a patch grid; LFM3-VL reduces).
- [ ] Formats each family accepts, including those not yet decoded here (WebP, GIF).
- [ ] A held-out evaluation set, separate from the calibration set, with the float model's answers
      to typed questions about each picture, including boxes and estimates where the family has
      them.

### Video

- [ ] Clips with real motion, scene cuts and static shots, at the frame counts and reductions each
      family uses (d1, d1-Omni, d3, SenseNova). Today there are 9 video answers per model, too few
      to judge anything.
- [ ] Time-span questions with known answers, for SenseNova's localization read-out.

### Audio (d1-Omni)

- [ ] Real speech: several speakers, accents and languages, quiet and noisy rooms, telephone
      bandwidth, overlapping speakers. Today's set is silence, tones, sweeps, noise and two short
      recordings; accuracy on real speech is unmeasured even for the float encoder path.
- [ ] Non-speech sound: music, alarms, machinery, environmental sound.
- [ ] Lengths from under a second to the encoder's maximum, and compressed formats as well as WAV.
- [ ] A held-out evaluation set with the float model's answers.

## Work, once the material exists

1. Statistics per tower layer over the calibration set (the trunk's tooling, pointed at the
   tower's matrices).
2. An 8-bit integer tower first, judged two ways: tower features against the float tower, and
   whole-model answers against float32 on the held-out set. Then the other formats.
3. Check whether a trunk calibrated on text only still holds when the tower is quantized too, and
   recalibrate the trunk on mixed requests if it does not.
4. Each backend: the integer forms of the tower's operations (patch embedding, attention with
   position terms, the projector), with the float tower kept as the reference and as an option.
5. One file per format beside the float tower in each model's repository; figures in the card.

## Related gaps

- Picture answers for `pplx`, `h2o` and `d3` on calibrated files.
- `h2o`'s box questions, fetching pictures by URL, video files for SenseNova.
