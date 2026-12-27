"""The release's own answers and vision features for requests with media: the float reference for gds's vision path.

  vision_ref.py RELEASE_DIR REQUESTS.jsonl MEDIA_DIR OUT_ANSWERS.jsonl OUT_FEATURES.safetensors [THREADS]

The release's float32 model under HF transformers on CPU (fp32 holds the bf16 release exactly), through its own
`system_one`. Per request: the answers (OUT_ANSWERS.jsonl, `{"id", "answers"}`, for `gds check --requests --expect`)
and what the projector hands the language model, before any language layer (OUT_FEATURES.safetensors,
`<id>.image_features` and `<id>.video_features`, [tokens, hidden], for `gds vision --expect`).
Requests are in gds's JSON, as for media_ref.py. A request the release refuses is written as `{"id", "refused"}`."""
import sys, os, io, json, time, base64
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoModel
rel, src, media_dir, out, out_st = sys.argv[1:6]
torch.set_num_threads(int(sys.argv[6]) if len(sys.argv) > 6 else 8)
m = AutoModel.from_pretrained(rel, trust_remote_code=True, dtype=torch.float32).eval()
media = sys.modules[type(m).__module__.rsplit(".", 1)[0] + ".media"]

seen = []
projector = next(mod for name, mod in m.named_modules() if name.endswith("multi_modal_projector"))
projector.register_forward_hook(lambda mod, args, output: seen.append(output.detach().float().cpu()))


def picture(item):
    if isinstance(item, dict) and "path" in item:
        return Image.open(os.path.join(media_dir, item["path"]))
    text = item if isinstance(item, str) else item.get("data") or item.get("base64") or item.get("data_base64")
    return Image.open(io.BytesIO(base64.b64decode(text.split(",", 1)[1] if text.startswith("data:") else text, validate=True)))


def item(x):
    if isinstance(x, dict) and x.get("type") == "video":
        return media.Media("video", [picture(f) for f in x["frames"]], fps=x.get("fps"))
    return media.Media("image", picture(x))


def once(feats, sets):
    """The release runs a request's questions in sets of 16 and its pictures once per set, in one batch: keep one copy,
    after checking that the others are the same but for float noise."""
    if sets == 1 or len(feats) % sets: return feats
    first, *rest = feats.chunk(sets)
    return first if all((x - first).norm() <= 1e-4 * first.norm() for x in rest) else feats


done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
tensors = {}
with open(out, "a") as f, torch.inference_mode():
    for i, line in enumerate(open(src)):
        row = json.loads(line); req = row.get("request", row); rid = row.get("id", str(i))
        if rid in done: continue
        items = [item(x) for x in req.get("media") or []]
        seen.clear(); t = time.time()
        try:
            answer = m.system_one(req.get("state"), req["questions"], media=items or None)
        except ValueError as e:
            f.write(json.dumps({"id": rid, "refused": str(e)}) + "\n"); f.flush(); continue
        # one forward fills the pictures' placeholders, then the videos': the first call of each kind is the request's
        kinds = [k for k in ("image", "video") if any(x.type == k for x in items)]
        sets = -(-len(req["questions"]) // getattr(m.config, "d1_set_size", 16))
        for kind, feats in zip(kinds, seen):
            tensors[f"{rid}.{kind}_features"] = once(feats, sets).contiguous().clone()
        f.write(json.dumps({"id": rid, "answers": answer["answers"], "seconds": round(time.time() - t, 2)}, default=float) + "\n")
        f.flush()
        print(rid, round(time.time() - t, 1), "s", flush=True)
save_file(tensors, out_st)
print("requests done; feature tensors", len(tensors))
