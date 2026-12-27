"""internlm/Intern-Decision: `validate_request` and `HFBackend.encode` of the release's inference.py. It opens pictures by
path; the paths here name the pictures already opened, so that the request's own files are read once."""
import os, sys, types


def opened(t, release):
    """`t` (`dq.Text`) with the release's processor. Returns the function that puts a request's pictures where it opens them."""
    from pathlib import Path
    from transformers import AutoProcessor
    b = t.backend; b.processor = AutoProcessor.from_pretrained(release, local_files_only=True); b.processor.tokenizer = b.tokenizer; b.media_root = Path("/")
    held = {}

    class Opened:
        def __init__(self, path): self.image = held[path.name]
        def __enter__(self): return self.image
        def __exit__(self, *_): pass
    t.mod.Image = types.SimpleNamespace(open=Opened)

    def placed(request, images, videos):
        if videos: raise ValueError("no video")
        held.clear(); held.update({f"p{i}": x for i, x in enumerate(images)})
        return {**request, **({"images": list(held)} if images else {})}
    return placed


def adapter(release):
    os.environ["DQ_BUNDLE"] = release
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "intern"))
    import dq
    return dq


def open_release(release):
    t = adapter(release).Text(); placed = opened(t, release)

    def encode(request, images, videos):
        _, batch, ends = t.backend.encode(t.mod.validate_request(placed(request, images, videos)))
        ids = batch["input_ids"][0].tolist()
        return [{"ids": ids, "state": len(ids), "group": [-1] * len(ids), "ends": ends.tolist()}], batch
    return encode


def answerer(release, *_):
    """The release's `DecisionEngine` in float32, with its tower."""
    import torch
    from transformers import Qwen3_5ForConditionalGeneration
    dq = adapter(release); dec = dq.Decider(torch.get_num_threads()); placed = opened(dec, release)
    dec.full.model.visual = Qwen3_5ForConditionalGeneration.from_pretrained(release, dtype=torch.float32, local_files_only=True, attn_implementation="sdpa").eval().model.visual

    def answer(request, images, videos):
        out = dec.engine.predict(placed(request, images, videos))
        return {"answers": {k: dq.gds_answer(a) for k, a in out["answers"].items()}, "usage": {"input_tokens": out["usage"]["input_tokens"], "output_tokens": 0}}
    return answer
