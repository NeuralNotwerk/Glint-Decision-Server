"""The release's own token ids and pixel tensors for requests with media, for `gds media --expect`.

  media_ref.py RELEASE_DIR REQUESTS.jsonl MEDIA_DIR OUT.jsonl OUT.safetensors

As tokens_ref.py, with the release's media reader (media.py, its processor) and no model: per request, every packed
sequence (ids, state length, each token's question, every answer slot of every question) and, per question and
slot, the answer tokens in OUT.jsonl, and what the processor hands the vision tower in OUT.safetensors: `<id>.pixel_values` and
`<id>.image_grid_thw` for its pictures, `<id>.pixel_values_videos` and `<id>.video_grid_thw` for its videos, and
`<id>.audio<k>.mel` [frames, bands] for each clip, the request's media first and then its spoken questions.

A request is in gds's JSON: `media` items are data URLs, `{"type": "image", "path": ...}` under MEDIA_DIR, or
`{"type": "video", "fps": f, "frames": [...]}`; audio items and spoken questions as ref_audio.py reads them. Each picture reaches the release as `Image.open` gives it.

The pixels depend on the machine: torchvision resizes 8-bit pictures in integers on a processor with AVX2 and in
float elsewhere. The first output line says which this run was."""
import sys, os, io, json, base64, importlib, importlib.util, types
rel, src, media_dir, out, out_st = sys.argv[1:6]
spec = importlib.util.spec_from_file_location("d1rel", os.path.join(rel, "__init__.py"), submodule_search_locations=[rel])
pkg = types.ModuleType("d1rel"); pkg.__path__ = [rel]; pkg.__spec__ = spec; sys.modules["d1rel"] = pkg
runner, prompt = importlib.import_module("d1rel.runner"), importlib.import_module("d1rel.prompt")
media = importlib.import_module("d1rel.media")
importlib.import_module("d1rel.lfm3")  # registers the answer lead
cfg = json.load(open(os.path.join(rel, "config.json")))
if cfg["model_type"].endswith(("_vl", "_omni")):
    importlib.import_module("d1rel.native_" + cfg["model_type"])  # registers the processor classes
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoTokenizer
import ref_audio
tok = AutoTokenizer.from_pretrained(rel, trust_remote_code=False)


class Reader(runner.SlotReader):
    def __init__(self):
        self.tokenizer = tok
        self.bos = tok.bos_token if isinstance(tok.bos_token, str) else ""
        self.lead = prompt.default_lead(cfg["model_type"], tok)
        self.state_style, self.system, self.option_style = prompt.DEFAULT_STATE_STYLE, prompt.DEFAULT_SYSTEM, "desc"
        self.processor = runner.auto_processor(rel)
        self._serve(types.SimpleNamespace(**{k: v for k, v in cfg.items() if k.startswith("d1_")}))


def picture(item):
    if isinstance(item, dict) and "path" in item:
        return Image.open(os.path.join(media_dir, item["path"]))
    text = item if isinstance(item, str) else item.get("data") or item.get("base64") or item.get("data_base64")
    return Image.open(io.BytesIO(base64.b64decode(text.split(",", 1)[1] if text.startswith("data:") else text, validate=True)))


def item(m):
    if isinstance(m, dict) and m.get("type") == "video":
        return media.Media("video", [picture(f) for f in m["frames"]], fps=m.get("fps"))
    if ref_audio.is_audio(m): return ref_audio.clip(media, m, media_dir)
    return media.Media("image", picture(m))


def slot_ids(q):
    """Per answer slot of a question, the tokens scored there, a group per option."""
    return [prompt.readout_ids(tok, s) for s in prompt.question_slots(q, tok)]


r = Reader(); n = 0; tensors = {}
print("torch", torch.__version__, "cpu", torch.backends.cpu.get_cpu_capability(), "max_pixels", r.max_pixels)
with open(out, "w") as f:
    for i, line in enumerate(open(src)):
        row = json.loads(line); req = row.get("request", row); rid = row.get("id", str(i))
        try:
            asked, aloud = ref_audio.questions(media, req["questions"], media_dir)
            for q in asked.values(): prompt.check_question(q, tok)
            qs = [prompt.as_question(q) for q in asked.values()]
            items = [item(m) for m in req.get("media") or []]
            seqs = r._sequences([(req.get("state"), qs, items)])
        except Exception as e:  # what the release refuses, gds must refuse
            f.write(json.dumps({"id": rid, "refused": f"{type(e).__name__}: {e}"}) + "\n"); n += 1
            continue
        for key, value in seqs[0][6].items():
            if torch.is_tensor(value) and key not in ("input_features", "feature_attention_mask"):
                tensors[f"{rid}.{key}"] = value.contiguous()
        clips = [x for x in items if x.type == "audio"] + aloud
        for k, part in enumerate(r.media.encode(clips)[1] if clips else []):
            tensors[f"{rid}.audio{k}.mel"] = torch.as_tensor(part["input_features"])[0].T.contiguous().clone()
        f.write(json.dumps({"id": rid,
                            "sequences": [{"ids": s[2], "state": s[3], "group": s[4], "ends": [e[0] for e in s[5]],
                                           "slots": s[5]} for s in seqs],
                            "readouts": [slot_ids(q) for q in qs]}) + "\n"); n += 1
save_file(tensors, out_st)
print("requests", n, "tensors", len(tensors), "lead", repr(r.lead), "set_size", r.set_size, "attention", r.attention)
