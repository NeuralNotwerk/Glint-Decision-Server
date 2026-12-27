"""The release's audio encoder and projector on the mel frames gds computed: the encoder alone, without the difference
between the two feature extractors.

  audio_encoder_ref.py RELEASE_DIR OURS.safetensors OUT.safetensors [THREADS]

OURS is what `gds vision --out` wrote (`<id>.audio<k>.mel` [frames, bands]); OUT gets `<id>.audio_features` [tokens,
hidden], each clip on its own in the release's float32, for `gds vision --expect`. In a clip with nearly empty bands (a
pure tone) the reference's mel is its own float32 rounding noise there, which the logarithm makes visible: against the
release's own features such a clip shows the extractor's noise and not the encoder's error."""
import re, sys
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModel
rel, ours, out = sys.argv[1:4]
torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 8)
m = AutoModel.from_pretrained(rel, trust_remote_code=True, dtype=torch.float32).eval()
hearing = next(mod for mod in m.modules() if hasattr(mod, "get_audio_features") and hasattr(mod, "audio_encoder"))
clips = {}
for name, mel in load_file(ours).items():
    if found := re.fullmatch(r"(.+)\.audio(\d+)\.mel", name): clips.setdefault(found[1], {})[int(found[2])] = mel
with torch.inference_mode():
    feats = {f"{rid}.audio_features": torch.cat([hearing.get_audio_features(mels[k].T[None], torch.ones((1, len(mels[k])), dtype=torch.long)) for k in sorted(mels)])
             .contiguous() for rid, mels in clips.items()}
save_file(feats, out)
print(len(feats), "requests,", sum(len(v) for v in clips.values()), "clips")
