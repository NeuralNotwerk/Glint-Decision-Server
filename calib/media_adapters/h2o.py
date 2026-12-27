"""h2oai/h2o-lightning: the release's shim, and what vLLM 0.30.0, which the release pins, does with a picture: opened
upright, on white (`multimodal/media/image.py`), through HF's processor with the request's `max_pixels`. Every read is
unsure, so every question that may be read a second time is; the pixels are the first reads' and then the second reads'."""
import base64, io, os, sys


def opened(uri):
    from PIL import Image, ImageOps
    image = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))
    try: image = ImageOps.exif_transpose(image)
    except Exception: pass
    image.load()
    if image.mode == "RGB": return image
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        image = image.convert("RGBA"); white = Image.new("RGB", image.size, (255, 255, 255)); white.paste(image, mask=image.split()[3]); return white
    return image.convert("RGB")


def pictured(release, processor, budgets, server):
    """What stands for vLLM's part: pictures through the processor at a read's `max_pixels`, and the ids with as many placeholders."""
    least = processor.size["shortest_edge"]

    def pictures(ids, urls, max_pixels):
        if max_pixels not in budgets: budgets[max_pixels] = processor(images=[opened(u) for u in urls], size={"shortest_edge": least, "longest_edge": max_pixels}, return_tensors="pt")
        budgets["last"] = max_pixels
        counts = (budgets[max_pixels]["image_grid_thw"].prod(-1) // 4).tolist(); pad = server().engine.tokenize("<|image_pad|>")[0]; out = []
        for i in ids: out += [i] * counts.pop(0) if i == pad else [i]
        assert not counts
        return out
    return pictures


def open_release(release):
    os.environ["DQ_BUNDLE"] = release
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "h2o"))
    import math, dq, torch
    from transformers import AutoImageProcessor
    budgets = {}
    server = dq.Server(lambda ids, labels: ([-math.log(len(labels))] * len(labels), None), pictured(release, AutoImageProcessor.from_pretrained(release), budgets, lambda: server))

    def encode(request, images, videos):
        if videos: raise ValueError("no video")
        budgets.clear(); ends = lambda ids: [len(ids) - 1]
        server.decide({**request, **({"images": [base64.b64encode(x.raw).decode() for x in images]} if images else {})})
        seen = [budgets[b] for b in sorted(k for k in budgets if k != "last")]
        return ([{"ids": ids, "state": len(ids), "group": [-1] * len(ids), "ends": ends(ids)} for ids, _ in server.engine.prompts],
                {k: torch.cat([s[k] for s in seen]) for k in ("pixel_values", "image_grid_thw")} if seen else {})
    return encode


def answerer(release, vision):
    """The release's shim over its float32 trunk (`dq.Decider`), a read's picture features and positions as HF's Qwen3.5 has them."""
    os.environ["DQ_BUNDLE"] = release
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "h2o"))
    import dq, json, torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    from transformers import AutoImageProcessor, Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model, Qwen3_5VisionModel
    dec = dq.Decider(torch.get_num_threads()); text = dec.model; cfg = Qwen3_5Config.from_pretrained(release); budgets = {}
    with safe_open(vision, "pt") as f: cfg.vision_config = type(cfg.vision_config)(**json.loads(f.metadata()["manifest"])["vision"]["config"])
    tower = Qwen3_5VisionModel._from_config(cfg.vision_config, dtype=torch.float32)
    tower.load_state_dict({k.split("visual.", 1)[1]: v.float() for k, v in load_file(vision).items()}, strict=True)
    with torch.device("meta"): whole = Qwen3_5Model(cfg)
    whole.language_model, whole.visual = text, tower.eval(); pad = dec.tok.encode("<|image_pad|>", add_special_tokens=False).ids[0]
    plain, embed, rotary = dec.read, text.embed_tokens, text.rotary_emb

    def read(ids, labels):
        if pad not in ids: return plain(ids, labels)
        seen = budgets[budgets["last"]]; t = torch.tensor([ids])
        rows = torch.cat(tuple(whole.get_image_features(seen["pixel_values"], seen["image_grid_thw"], return_dict=True).pooler_output))
        at, _ = whole.get_rope_index(t, mm_token_type_ids=(t == pad).long(), image_grid_thw=seen["image_grid_thw"], attention_mask=torch.ones_like(t))
        class Embedded:                                          # `dec.read` asks for these three
            weight = embed.weight
            def __call__(self, x): return embed(x).masked_scatter((x == pad)[..., None], rows.to(embed.weight.dtype))
        view = type("View", (), {"embed_tokens": Embedded(), "rotary_emb": staticmethod(lambda h, _: rotary(h, at[-3:])), "layers": text.layers, "norm": staticmethod(text.norm)})
        dec.model = view
        try: return plain(ids, labels)
        finally: dec.model = text
    dec.server = dq.Server(read, pictured(release, AutoImageProcessor.from_pretrained(release), budgets, lambda: dec.server))

    def answer(request, images, videos):
        if videos: raise ValueError("no video")
        budgets.clear()
        out = dec.answer({**request, **({"images": [base64.b64encode(x.raw).decode() for x in images]} if images else {})}); out.pop("detail"); return out
    return answer
