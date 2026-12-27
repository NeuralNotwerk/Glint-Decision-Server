"""vllm-sr/d3-*, grafanalabs/gavel-1-nano: `d3_runtime.py`'s `prepare`, then the prompt as `_run_images` and `_run_videos`
expand it. Control tokens spelled out in a request are left out of these requests (docs/d3.md)."""
import os, sys


def open_release(release):
    os.environ.update({"DQ_BUNDLE": release, "DQ_CONTROLS": "release"})
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "d3"))
    import dq
    rt, model = dq.runtime(), dq.prompter()
    model.processor = p = rt.load_processor(release)
    rt.configure_video_processor(p)
    model.image_unavailable = model.video_unavailable = None

    def video(frames, fps):
        if fps is None: return rt._frames_video(frames)
        import numpy as np
        at = rt.video_sample_indices(len(frames), fps)         # as `_decode_video` samples a file
        return rt._video([np.asarray(frames[i].convert("RGB")) for i in at], at, fps, len(frames))

    def encode(request, images, videos):
        model.load_videos = lambda v, strict=False: v
        q = model.prepare(request.get("state"), request["questions"], images, [video(*v) for v in videos])
        if q.errors: raise ValueError(str(q.errors))
        if not images and not videos: return [{"ids": q.sequences[k], "ends": [len(q.sequences[k]) - 1]} for k in q.keys], {}
        seen, out = q.media or {}, []
        for k in q.keys:
            if videos:
                pictures = [p.replace_image_token(seen, image_idx=i) for i in range(len(images))]
                ids = p.tokenizer(p.get_text_with_replacements([q.texts[k]], pictures, q.video_texts)[0][0], add_special_tokens=False)["input_ids"]
            else:
                seen = p(text=[q.texts[k]], images=q.images, return_tensors="pt"); ids = seen["input_ids"][0].tolist()
            assert len(ids) == q.lengths[k]
            out.append({"ids": ids, "ends": [len(ids) - 1]})
        return out, seen
    return encode


def answerer(release):
    os.environ.update({"DQ_BUNDLE": release, "DQ_CONTROLS": "release"})
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "d3"))
    import dq
    rt = dq.runtime(); d3 = rt.D3.from_pretrained(release, device="cpu", batch_size=1)
    assert d3.fast is None
    d3.backbone.float().eval()

    def answer(request, images, videos):
        d3.load_videos = lambda v, strict=False: v
        import numpy as np
        clips = []
        for frames, fps in videos:
            at = rt.video_sample_indices(len(frames), fps); clips.append(rt._video([np.asarray(frames[i].convert("RGB")) for i in at], at, fps, len(frames)))
        q = d3.prepare(request.get("state"), request["questions"], images, clips)
        if q.errors: raise ValueError(str(q.errors))
        return d3.respond(q, *d3.run(q))
    return answer
