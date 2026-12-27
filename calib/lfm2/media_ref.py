"""The release's own token ids, tiles and tower features for requests with pictures, for `gds media --family lfm2` and
`gds tower --family lfm2`.

  LQ_BUNDLE=<release snapshot> media_ref.py REQUESTS.jsonl MEDIA_DIR OUT.jsonl OUT.safetensors [VISION.safetensors FEATURES.safetensors]

The release's runner makes the prompt and calls its processor; a recorder stands in the model's place. No language model
is loaded. Written per request: the sequence in OUT.jsonl, and `<id>.pixel_values` and `<id>.image_grid_thw` in
OUT.safetensors, the tiles without their padding, a picture's grid as [tiles, height, width] of its first tile. The
release's patches are row by row; here they are in gds's order, 2 x 2 blocks, which is the order the projector joins them.

With a vision file (`vision_pack.py`) HF's tower and projector (`Lfm2VlModel.get_image_features`) run on the same tiles in
float32, which holds bfloat16 exactly, and FEATURES.safetensors gets `<id>.image_features`, [tokens, hidden].

A picture is opened as the release's documentation does (`transformers.image_utils.load_image`). A request the release
refuses, or fails on, is written as {"id", "refused"}."""
import base64, io, json, os, sys, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq, torch
from PIL import Image
from safetensors.torch import load_file, save_file
from transformers.image_utils import load_image


def picture(item, folder):
    if not isinstance(item, dict): raw = base64.b64decode(item.split(",", 1)[-1], validate=True)
    elif item.get("type", "image") != "image": raise ValueError("no video or audio")
    elif "path" in item: raw = open(os.path.join(folder, item["path"]), "rb").read()
    else: raw = base64.b64decode(item["data"].split(",", 1)[-1], validate=True)
    return load_image(Image.open(io.BytesIO(raw)))


class Recorder(lq.Recorder):
    """Keeps the pixel inputs too."""
    def forward(self, input_ids, logits_to_keep, attention_mask=None, **vision):
        self.vision = vision; return super().forward(input_ids, logits_to_keep)
    def answer(self, trunk, packed, lengths, **vision):
        self.vision = vision; return super().answer(trunk, packed, lengths)


def tower(path):
    from transformers.models.lfm2_vl.configuration_lfm2_vl import Lfm2VlConfig
    from transformers.models.lfm2_vl.modeling_lfm2_vl import Lfm2VlModel
    cfg = Lfm2VlConfig.from_pretrained(lq.BUNDLE); cfg.text_config.num_hidden_layers = 1; cfg.text_config.layer_types = cfg.text_config.layer_types[:1]
    with torch.device("meta"): model = Lfm2VlModel._from_config(cfg, attn_implementation="sdpa")
    want = {k for k in model.state_dict() if not k.startswith("language_model.")}
    state = {k.removeprefix("vision.model."): v.float() for k, v in load_file(path).items()}
    # transformers names the tower's inner module or not, by version
    if not want & set(state): sys.exit("the vision file's names are not this library's")
    state = {k if k in want else k.replace("vision_tower.vision_model.", "vision_tower."): v for k, v in state.items()}
    assert set(state) == want, sorted(set(state) ^ want)[:5]
    model.load_state_dict(state, strict=False, assign=True)
    return model.eval()


def main():
    src, folder, out, out_px = sys.argv[1:5]; vision, out_features = sys.argv[5:7] if len(sys.argv) > 5 else (None, None)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
    model = Recorder(json.load(open(os.path.join(lq.BUNDLE, "config.json"))))
    runner = lq.release("runner").SystemOne(model=model, tokenizer=lq.tokenizer(), device="cpu")
    see = tower(vision) if vision else None; tensors, features, n, refused = {}, {}, 0, 0
    with open(out, "w") as f:
        for row in lq.read_rows(src):
            rid, request = row["id"], row["request"]; n += 1; model.calls.clear(); model.vision = {}
            try:
                media = request.get("media") or request.get("images") or []; qs = list(lq.questions_of(request).values())
                shown = [picture(m, folder) for m in media]; runner.run([(request.get("state"), qs, shown)])
                v = model.vision; shapes = v.get("spatial_shapes"); long = 0 if shapes is None else int((shapes[:, 0] * shapes[:, 1]).max())
                # the tower's own check (`resize_positional_embeddings`), which the recorder does not reach
                if long and long > v["pixel_values"].shape[1]: raise ValueError(f"a tile of {long} patches; the processor holds {v['pixel_values'].shape[1]}")
            except (RuntimeError, ValueError, KeyError, TypeError) as e:
                f.write(json.dumps({"id": rid, "refused": f"{type(e).__name__}: {e}"[:200]}) + "\n"); refused += 1; continue
            trunk, rows = model.calls[0]
            for _, more in model.calls[1:]: rows = rows + more
            f.write(json.dumps({"id": rid, "sequences": [lq.sequence(trunk, rows)]}) + "\n")
            if not v: continue
            tiles, grids, k = [], [], 0
            for px, (h, w) in zip(v["pixel_values"], shapes.tolist()):
                block = torch.arange(h * w).view(h // 2, 2, w // 2, 2).permute(0, 2, 1, 3).reshape(-1); tiles.append(px[:h * w][block])
            # which tiles are one picture's: the processor's own rows and columns, one picture at a time
            for im in shown:
                p = runner.processor.image_processor([lq.release("runner").cap_pixels(im)], return_row_col_info=True)
                rows_, cols = int(p["image_rows"][0]), int(p["image_cols"][0]); count = rows_ * cols + (rows_ * cols > 1)
                grids.append([count, *shapes[k].tolist()]); k += count
            assert k == len(tiles)
            tensors[f"{rid}.pixel_values"] = torch.cat(tiles).reshape(-1).contiguous().clone(); tensors[f"{rid}.image_grid_thw"] = torch.tensor(grids)
            if see is not None:
                with torch.inference_mode(): features[f"{rid}.image_features"] = torch.cat(see.get_image_features(**v, return_dict=True).pooler_output).contiguous().clone()
    save_file(tensors, out_px)
    if see is not None: save_file(features, out_features)
    print(f"{n} requests, {refused} refused, {sum(t.numel() for k, t in tensors.items() if 'pixel' in k)} pixel values, {len(features)} feature tensors", lq.versions(), torch.backends.cpu.get_cpu_capability())


if __name__ == "__main__": main()
