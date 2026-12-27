"""sensenova/SenseNova-Decision-4B: `DecisionProcessor.encode` of the release, in both of its request forms. gds's own
`media` list is handed over as the release's `images` or `videos`; a clip given by its frame rate gets the times that says.
The pixels are the pictures every question sees, then each question's own."""
import base64, os, sys


def processor(release):
    sys.path.insert(0, release)
    import json
    from sensenova_decision import processing
    from transformers import AutoProcessor
    cfg = json.load(open(os.path.join(release, "sensenova_decision", "config.json")))
    return cfg, processing.DecisionProcessor(AutoProcessor.from_pretrained(os.path.join(release, "native")), cfg["backbone"], cfg["codes"], cfg["settings"], cfg["head"])


def native(request, images, videos):
    """gds's `media` as the release's `images` or `videos`."""
    url = lambda x: f"data:image/png;base64,{base64.b64encode(x.raw).decode()}"
    out = dict(request)
    if images: out["images"] = [url(x) for x in images]
    if videos: out["videos"] = [{"frames": [url(x) for x in f], "timestamps": [i / r for i in range(len(f))], "duration": len(f) / r} for f, r in videos]
    return out


def open_release(release):
    _, proc = processor(release)
    import torch
    from sensenova_decision import structured

    def encode(request, images, videos):
        request = native(request, images, videos)
        shared = []
        if structured.is_structured(request): structured._Assets(request.get("assets", {}), None).expand(request["state"], shared)
        rows, seen, own = [], {}, []
        for _, q in proc.encode(request):
            ids = q.inputs["input_ids"][0].tolist()
            rows.append({"ids": ids, "state": 0, "group": [1] * len(ids), "ends": [len(ids) - 1], "slots": [q.positions or [len(ids) - 1]]})
            if "pixel_values_videos" in q.inputs: seen = {k: q.inputs[k] for k in ("pixel_values_videos", "video_grid_thw")}
            elif "pixel_values" in q.inputs:
                px, grid = q.inputs["pixel_values"], q.inputs["image_grid_thw"]
                n = len(shared) if structured.is_structured(request) else len(grid); at = int(grid[:n].prod(-1).sum())
                if n and not own: own.append((px[:at], grid[:n]))
                if n < len(grid): own.append((px[at:], grid[n:]))
        if own: seen = {"pixel_values": torch.cat([p for p, _ in own]), "image_grid_thw": torch.cat([g for _, g in own])}
        return rows, seen
    return encode


def answerer(release):
    cfg, proc = processor(release)
    from safetensors.torch import load_file
    from sensenova_decision import model as M, structured
    model = M.DecisionModel(cfg["backbone"], cfg["head"]).float().eval()
    model.load_state_dict({k.removeprefix("model."): v for k, v in load_file(os.path.join(release, "model.safetensors")).items()}, strict=True)

    def answer(request, images, videos):
        request = native(request, images, videos); tokens = 0; answers = {}
        for name, q in proc.encode(request):
            answers[name] = model(q, request["questions"][name].get("criteria")); tokens += q.inputs["input_ids"].numel()
        return structured.format_response(request, {"answers": answers, "usage": {"input_tokens": tokens, "output_tokens": 0}})
    return answer
