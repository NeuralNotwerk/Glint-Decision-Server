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


def open_release(release):
    os.environ["DQ_BUNDLE"] = release
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "h2o"))
    import math, dq, torch
    from transformers import AutoImageProcessor
    processor = AutoImageProcessor.from_pretrained(release); least = processor.size["shortest_edge"]; budgets = {}

    def pictures(ids, urls, max_pixels):
        if max_pixels not in budgets: budgets[max_pixels] = processor(images=[opened(u) for u in urls], size={"shortest_edge": least, "longest_edge": max_pixels}, return_tensors="pt")
        counts = (budgets[max_pixels]["image_grid_thw"].prod(-1) // 4).tolist(); pad = server.engine.tokenize("<|image_pad|>")[0]; out = []
        for i in ids: out += [i] * counts.pop(0) if i == pad else [i]
        assert not counts
        return out
    server = dq.Server(lambda ids, labels: ([-math.log(len(labels))] * len(labels), None), pictures)

    def encode(request, images, videos):
        if videos: raise ValueError("no video")
        budgets.clear(); ends = lambda ids: [len(ids) - 1]
        server.decide({**request, **({"images": [base64.b64encode(x.raw).decode() for x in images]} if images else {})})
        seen = [budgets[b] for b in sorted(budgets)]
        return ([{"ids": ids, "state": len(ids), "group": [-1] * len(ids), "ends": ends(ids)} for ids, _ in server.engine.prompts],
                {k: torch.cat([s[k] for s in seen]) for k in ("pixel_values", "image_grid_thw")} if seen else {})
    return encode
