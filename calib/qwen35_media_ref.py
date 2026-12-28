"""The releases' own token ids, pixel tensors and tower features for requests with media, for the families on the Qwen3.5
trunk: `gds media --family F --expect ... --expect-pixels ...` and `gds tower --family F --expect ...`.

  qwen35_media_ref.py FAMILY RELEASE_DIR REQUESTS.jsonl MEDIA_DIR OUT.jsonl OUT.safetensors [VISION.safetensors FEATURES.safetensors]

Everything in front of the model is the release's own code; the adapters are in `media_adapters/FAMILY.py`. No language
model is loaded. Per request: every sequence's ids and answer positions in OUT.jsonl, and in OUT.safetensors what the
processor hands the tower: `<id>.pixel_values`, `<id>.image_grid_thw`, `<id>.pixel_values_videos`, `<id>.video_grid_thw`.

With a vision file (`vision_pack.py`) the tower of HF transformers is run on them in float32, which holds bfloat16
exactly, and FEATURES.safetensors gets `<id>.image_features` and `<id>.video_features`, [tokens, hidden]. That needs
about 1.5 GB, and 30 GB for a picture of 65,000 patches (the most Intern-Decision takes): OUT_PATCHES (default 8000)
leaves larger pictures out of the features.

A request is in gds's JSON: `media` holds {"type": "image", "path": ...} under MEDIA_DIR or {"type": "video", "fps": f,
"frames": [...]}. These releases take pictures and videos as two lists, so a mixed list is parted, pictures first.
A request the release refuses is written as {"id", "refused"}. The pixels depend on the machine: torchvision resizes
8-bit pictures in integers on a processor with AVX2 and in float elsewhere."""
import base64, importlib, io, json, os, sys
import torch
from PIL import Image
from safetensors.torch import load_file, safe_open, save_file
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
MOST = int(os.environ.get("OUT_PATCHES", 8000))


def picture(item, folder):
    """As PIL opens it, with the file's bytes beside it for a release that does the opening itself."""
    if isinstance(item, dict) and "path" in item: raw = open(os.path.join(folder, item["path"]), "rb").read()
    else:
        text = item if isinstance(item, str) else item.get("data")
        raw = base64.b64decode(text.split(",", 1)[1] if text.startswith("data:") else text, validate=True)
    image = Image.open(io.BytesIO(raw)); image.raw = raw
    return image


def parted(request, folder):
    """The request without its media, its pictures as PIL gives them, and its videos as (frames, fps)."""
    rest = {k: v for k, v in request.items() if k not in ("media", "images", "videos")}
    media = request.get("media") or [*(request.get("images") or []), *(request.get("videos") or [])]
    is_video = lambda m: isinstance(m, dict) and m.get("type") == "video"
    return rest, [picture(m, folder) for m in media if not is_video(m)], [([picture(f, folder) for f in m["frames"]], m.get("fps")) for m in media if is_video(m)]


def tower(path):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
    with safe_open(path, "pt") as f: about = json.loads(f.metadata()["manifest"])["vision"]
    with torch.device("meta"): model = Qwen3_5VisionModel(Qwen3_5VisionConfig(**about["config"]))
    state = {k.split("visual.", 1)[1]: v.float() for k, v in load_file(path).items() if "visual." in k}
    model.load_state_dict(state, strict=True, assign=True)
    # what is computed at construction and not stored
    fresh = Qwen3_5VisionModel._from_config(Qwen3_5VisionConfig(**{**about["config"], "depth": 1}))
    rope = next(n for n in ("rotary_pos_emb", "rotary_emb") if hasattr(fresh, n)) # its name before and after transformers 5.27
    setattr(model, rope, getattr(fresh, rope))
    model.set_attn_implementation("sdpa")
    assert not [n for n, b in [*model.named_buffers(), *model.named_parameters()] if b.is_meta], "a tensor was left without values"
    return model.eval()


def main():
    family, release, requests, folder, out, out_st = sys.argv[1:7]
    vision, out_features = sys.argv[7:9] if len(sys.argv) > 7 else (None, None)
    encode = importlib.import_module(f"media_adapters.{family}").open_release(release)
    see = tower(vision) if vision else None
    tensors, features, n, refused, left = {}, {}, 0, 0, []
    with open(out, "w") as f:
        for line in open(requests):
            row = json.loads(line); rid = row["id"]; n += 1
            try: sequences, seen = encode(*parted(row.get("request", row), folder))
            except (ValueError, KeyError, TypeError) as e:
                f.write(json.dumps({"id": rid, "refused": f"{type(e).__name__}: {e}"[:200]}) + "\n"); refused += 1; continue
            f.write(json.dumps({"id": rid, "sequences": [{"ids": s["ids"], "state": s.get("state", 0), "group": s.get("group", [1] * len(s["ids"])), "ends": s["ends"]} for s in sequences]}) + "\n")
            for pixels, grid, name in (("pixel_values", "image_grid_thw", "image_features"), ("pixel_values_videos", "video_grid_thw", "video_features")):
                if seen.get(pixels) is None: continue
                px, thw = seen[pixels].float().contiguous().clone(), seen[grid].long().contiguous().clone()
                tensors[f"{rid}.{pixels}"], tensors[f"{rid}.{grid}"] = px, thw
                if see is None: continue
                if (thw[:, 1] * thw[:, 2]).max() > MOST: left.append(rid); continue
                with torch.inference_mode(): features[f"{rid}.{name}"] = see(px, grid_thw=thw).pooler_output.contiguous().clone()
    save_file(tensors, out_st)
    if see is not None: save_file(features, out_features)
    import transformers
    print(f"{n} requests, {refused} refused, {sum(v.numel() for k, v in tensors.items() if 'pixel' in k)} pixel values, {len(features)} feature tensors"
          + (f", left out as too large: {left}" if left else "") + f"; transformers {transformers.__version__}, AVX2 {torch.backends.cpu.get_cpu_capability()}")


if __name__ == "__main__": main()
