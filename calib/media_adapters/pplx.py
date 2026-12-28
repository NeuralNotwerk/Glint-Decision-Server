"""perplexity-ai/pplx-decider-flash, grafanalabs/gavel-1-flash, THX-02, LemonDecider: the package's own `Encoder`, with the picture
budget `Decider.__init__` sets."""
import inspect, json, os, sys


def open_release(release):
    os.environ["DQ_BUNDLE"] = release
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pplx"))
    import dq
    from transformers import AutoProcessor
    protocol, model = dq.release(); arch = dq.config()["decision"]
    p = AutoProcessor.from_pretrained(release); p.tokenizer.padding_side = "left"
    given = json.load(open(os.path.join(release, "decision_config.json"))).get("max_pixels")
    p.image_processor.size = {"shortest_edge": model.MIN_PIXELS, "longest_edge": int(given or model.LEGACY_MAX_PIXELS)}
    encoder = protocol.Encoder(p, arch["codes"])

    def encode(request, images, videos):
        if videos: raise ValueError("no video")
        plan = encoder.plan({**request, **({"images": images} if images else {})}, arch["max_length"])
        first = plan[0]
        return [{"ids": c.input_ids.tolist(), "ends": c.markers.tolist()} for c in plan], {"pixel_values": first.pixel_values, "image_grid_thw": first.image_grid_thw}
    return encode


def answerer(release, *_):
    """The package's own `Decider` on the CPU, which holds the model in float32: its plan, its reference pass."""
    os.environ["DQ_BUNDLE"] = release
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pplx"))
    import dq, torch
    if dq.lemon():
        dec = dq.lemon_module().DecisionModel(release, device="cpu"); dec.model.float()

        def answer(request, images, videos):
            if videos: raise ValueError("no video")
            return dec.predict(request.get("state", ""), request.get("questions"), images)
        return answer
    protocol, model = dq.release(); locate = {"locate": False} if "locate" in inspect.signature(model.Decider.__init__).parameters else {}      # v1.3 only
    dec = model.Decider.from_pretrained(release, device="cpu", cpu_threads=torch.get_num_threads(), **locate); most = dq.config()["decision"]["max_length"]

    def answer(request, images, videos):
        if videos: raise ValueError("no video")
        out, tokens = {}, 0
        for c in dec.encoder.plan({**request, **({"images": images} if images else {})}, most):
            tokens += c.length
            for key, logits in zip(c.keys, dec.reference_logits([c])[0], strict=True):
                out[key] = protocol.answer(request["questions"][key], (torch.tensor(logits) / dec.temperature).softmax(-1).tolist())
        return {"answers": out, "usage": {"input_tokens": tokens, "output_tokens": 0}}
    return answer
