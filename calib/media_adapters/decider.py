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


def answerer(release, vision):
    """`VisionReader.score` with the text model in float32 in the image-text model, as `VisionReader.__init__` puts it there."""
    encode = open_release(release)
    import dq, torch
    from decider.systemone import combine_isolated
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForImageTextToText
    dec = dq.Decider(); cfg = AutoConfig.from_pretrained(os.path.join(release, "vision"))
    with torch.device("meta"): vlm = AutoModelForImageTextToText.from_config(cfg, dtype=torch.float32)
    vlm.model.language_model = dec.model; vlm.lm_head = None
    tower = type(vlm.model.visual)._from_config(cfg.vision_config, dtype=torch.float32)
    tower.load_state_dict({k.split("visual.", 1)[1]: v.float() for k, v in load_file(vision).items()}, strict=True); vlm.model.visual = tower; vlm.eval()
    pad = dec.tok.convert_tokens_to_ids("<|image_pad|>")

    def answer(request, images, videos):
        (seq,), seen = encode(request, images, videos)
        rqs, index, items, _, T = dq.prepare(dec.tok, request, dec.serve); p = []; n = seq["state"]
        for k, (it, t) in enumerate(zip(items, T)):
            ids = torch.tensor([seq["ids"][:n] + [i for i, g in zip(seq["ids"], seq["group"]) if g == k + 1]])
            h = vlm.model(input_ids=ids, attention_mask=torch.ones_like(ids), mm_token_type_ids=(ids == pad).long(), use_cache=False, **seen).last_hidden_state[0, -1]
            p.append(((dec.head[:it["nopts"][0]] @ h) / t).softmax(-1).tolist())
        probs = [combine_isolated([p[s + j][1] for j in range(k)])[0] if kind == "iso" else p[s] for _, kind, s, k in index]
        return {"answers": {m["id"]: dq.gds_answer(m, q) for m, q in zip(dq.meta_of(rqs), probs)}, "usage": {"input_tokens": len(seq["ids"]), "output_tokens": 0}}
    return answer
