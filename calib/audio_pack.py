"""The audio section of a d1q file: an omni release's audio encoder and its projector, copied as they are.

  audio_pack.py RELEASE_DIR OUT.safetensors [--into MODEL.d1q.safetensors]

As vision_pack.py, for the tensors that hear: `audio_encoder` and `audio_projector`, byte for byte in their own
precision (bfloat16), under `audio.<the release's name>`. The speech OUTPUT's tensors (`codebook_embedding`, the codes
of generated speech, and `depth_decoder`, which predicts them) are left out: a decision never speaks. gds takes OUT
with `--audio OUT`, or MODEL with the section added (`--into`; the vision section can be added the same way first)."""
import vision_pack

vision_pack.main("audio", ("audio_encoder", "audio_projector"), ("codebook_embedding", "depth_decoder", "vision_tower", "multi_modal_projector"))
