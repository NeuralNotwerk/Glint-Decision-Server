"""StrandsAgents/strands-decider (Qwen3.5 trunks): the package's own image code (`images.py`, and what `vision.py`'s
`_fit_images` does with it) and its Pillow processor, without a model."""
import base64, json, os, sys


def open_release(release):
    os.environ["DQ_BUNDLE"] = release
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "strands"))
    import dq
    from strands_decider import images as I, prompting as P
    from strands_decider.schema import SystemOneRequest
    from strands_decider.vision import VisionEngineConfig
    from transformers import Qwen2VLImageProcessorPil
    config = dq.release_config(); limits = VisionEngineConfig(); tok = dq.tokenizer(); window = config["max_length"]
    processor = Qwen2VLImageProcessorPil.from_pretrained(config["base_model"], revision=json.load(open(os.path.join(release, "provenance.json")))["base_model_revision"])

    def encode(request, images, videos):
        if videos: raise ValueError("no video")
        req = SystemOneRequest(**{**request, "images": [base64.b64encode(x.raw).decode() for x in images]})
        if len(req.images) > limits.max_images: raise ValueError(f"{len(req.images)} images")
        seen, state = {}, P.render_state(req.state)
        if req.images:
            seen = processor(images=[I.fit_image(I.decode_image(b, limits.max_image_pixels), limits.image_long_side) for b in req.images], return_tensors="pt")
            state = I.expand_image_tokens(I.render_image_state(req.state, len(req.images)), I.image_tokens_for_grid(seen["image_grid_thw"].tolist(), processor.merge_size))
        rendered = [P.render_question(q) for q in req.questions.values()]
        s = tok(state, add_special_tokens=True)["input_ids"]; qs = tok([r.text for r in rendered], add_special_tokens=False)["input_ids"]
        if len(s) + max(map(len, qs)) > window: raise ValueError("over the context window")
        out = []
        for part in dq.passes(s, qs):
            one = {"ids": list(s), "state": len(s), "group": [-1] * len(s), "ends": []}
            for j, k in enumerate(part):
                one["ids"] += qs[k]; one["group"] += [j + 1] * len(qs[k]); one["ends"].append(len(one["ids"]) - 1)
            out.append(one)
        return out, seen
    return encode


def answerer(release, *_):
    """The package's own `VisionEngine`, its bfloat16 base and adapter in float32."""
    os.environ["DQ_BUNDLE"] = release
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "strands"))
    import dq
    from strands_decider import vision as V
    from strands_decider.cpu_kernels import install
    from strands_decider.schema import SystemOneRequest
    install(); engine = V.load_vision_engine(release, V.VisionEngineConfig(device="cpu")); engine.model.float()

    def answer(request, images, videos):
        out = engine.evaluate(SystemOneRequest(**{**request, "images": [base64.b64encode(x.raw).decode() for x in images]})).model_dump()
        return {"answers": out["answers"], "usage": {"input_tokens": out["usage"]["input_tokens"], "output_tokens": 0}}
    return answer
