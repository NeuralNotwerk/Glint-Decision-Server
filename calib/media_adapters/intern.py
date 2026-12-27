"""internlm/Intern-Decision: `validate_request` and `HFBackend.encode` of the release's inference.py. It opens pictures by
path; the paths here name the pictures already opened, so that the request's own files are read once."""
import os, sys, types


def open_release(release):
    os.environ["DQ_BUNDLE"] = release
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "intern"))
    import dq
    from transformers import AutoProcessor
    t = dq.Text(); b = t.backend
    b.processor = AutoProcessor.from_pretrained(release, local_files_only=True); b.processor.tokenizer = b.tokenizer
    from pathlib import Path
    b.media_root = Path("/")
    held = {}

    class Opened:
        def __init__(self, path): self.image = held[path.name]
        def __enter__(self): return self.image
        def __exit__(self, *_): pass
    t.mod.Image = types.SimpleNamespace(open=Opened)

    def encode(request, images, videos):
        if videos: raise ValueError("no video")
        held.clear(); held.update({f"p{i}": x for i, x in enumerate(images)})
        _, batch, ends = b.encode(t.mod.validate_request({**request, **({"images": list(held)} if images else {})}))
        ids = batch["input_ids"][0].tolist()
        return [{"ids": ids, "state": len(ids), "group": [-1] * len(ids), "ends": ends.tolist()}], batch
    return encode
