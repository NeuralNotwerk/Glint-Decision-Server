"""Mapika/decider: the release's server up to the forward pass (`decider.serve._prepare_images`, `VisionReader.add_images`)
without a model. Pictures under names (`assets`) go through all of it; a request's `media` has no names, which the release
does not know: the rows are rendered from the state as it is and the pictures put in front in the same way.

`VisionReader` asks its processor for at most 768 x 768 pixels by `max_pixels` alone, which transformers before 5.27
ignores: both bounds are given here, which every version takes the same way."""
import os, sys


def open_release(release):
    os.environ["DQ_BUNDLE"] = release
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "decider"))
    import dq
    from decider import vision_reader as V
    from decider.images import decode_assets
    from transformers import AutoImageProcessor
    tok, serve = dq.tokenizer(), dq.settings(); ip = AutoImageProcessor.from_pretrained(os.path.join(release, "vision"))

    class Reader(V.VisionReader):
        def __init__(self):
            self.ip, self.merge = ip, ip.merge_size
            self.vs, self.pad, self.ve = (tok.convert_tokens_to_ids(t) for t in ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>"))
        def image_inputs(self, images):
            return self.ip(images=images, return_tensors="pt", size={"shortest_edge": ip.size["shortest_edge"], "longest_edge": V.MAX_PIXELS})
    serve.vr = Reader(); serve.tok = tok
    serve._prepare_s1 = lambda state, questions, independent: serve.prepare(tok, state, questions, independent, serve.ISOLATED, serve.MAX_STATE_TOKENS)

    def encode(request, images, videos):
        from fastapi import HTTPException
        if videos: raise ValueError("no video")
        seen = {}
        if len(images) > serve.MAX_IMAGES: raise ValueError(f"{len(images)} images")
        try:
            if request.get("assets"):
                r = serve.S1Req.model_validate(request); _, index, items, c, seen = serve._prepare_images(r.state, r.questions, r.independent, r.assets)
            else:
                _, index, items, c, _ = dq.prepare(tok, request, serve)
                if images: seen = serve.vr.add_images(items, [x.convert("RGB") for x in images])
            serve.check_size([len(it["ids"]) for it in items])
        except HTTPException as e: raise ValueError(e.detail) from e
        c += len(items[0]["ids"]) - (items[0]["slots"][0] + 1) + sum(int(g.prod()) // serve.vr.merge ** 2 + 2 for g in seen.get("image_grid_thw", []))
        ids = list(items[0]["ids"][:c]); group = [-1] * c; end = []
        for k, it in enumerate(items):
            assert it["ids"][:c] == ids[:c] and it["slots"] == [len(it["ids"]) - 1]
            ids += it["ids"][c:]; group += [k + 1] * (len(it["ids"]) - c); end.append(len(ids) - 1)
        return [{"ids": ids, "state": c, "group": group, "ends": [end[s + k - 1] for _, _, s, k in index]}], seen
    return encode
