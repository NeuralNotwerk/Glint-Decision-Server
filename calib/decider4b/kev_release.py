"""jaredpalmer/kev's adapter releases (kev-4b, kev-0.8b) for the scripts in this folder: a LoRA adapter, a pointer
head and settings (`head.pt`) on a Qwen3.5 base model. dq.py uses this module when DQ_BUNDLE holds a `head.pt`.

Environment: DQ_BUNDLE = the adapter's snapshot folder; DQ_BASE = the base model's snapshot folder, at the revision
`head.pt` names; DQ_RELEASE_CODE = a checkout of the release's code (the folder that holds the `kev` package).

The adapter is merged into the base in float32 as the model is loaded, before anything is measured or quantized:
W + (alpha / r) B A, which is what the release's own loader does (peft's merge_and_unload). Nothing downstream, and no
model file, ever sees an adapter. kev_ref.py holds the merged weights and the answers to the release's own loader.

  kev_release.py OUT_DIR      the folder `gds` takes as --release: `tokenizer.json` (the adapter's own copy: see
                              tokenizer()) and `config.json` (the text trunk's, with the request rules,
                              limits and temperature under "decider"). `head.pt` is a pickle, which gds does not read."""
import json, os, re, sys

BUNDLE, BASE, CODE = (os.environ.get(k, "") for k in ("DQ_BUNDLE", "DQ_BASE", "DQ_RELEASE_CODE"))


def runtime():
    """The release's own modules: (kev.model, kev.api)."""
    if CODE and CODE not in sys.path: sys.path.insert(0, CODE)
    from kev import api, model
    return model, api


def meta():
    """`head.pt`: the head's tensors, the base and its revision, the temperature. Tensors and plain values only."""
    import torch
    m = torch.load(os.path.join(BUNDLE, "head.pt"), map_location="cpu", weights_only=True)
    if m.get("weights", "lora") != "lora": raise SystemExit("a full-weight kev checkpoint: only adapter releases are handled here")
    if m.get("option_isolation") or m.get("special_embeddings"): raise SystemExit("option isolation and trained delimiter embeddings are not handled")
    rev = m.get("base_revision")
    if rev and re.fullmatch(r"[0-9a-f]{40}", os.path.basename(os.path.normpath(BASE))) and os.path.basename(os.path.normpath(BASE)) != rev:
        raise SystemExit(f"DQ_BASE is not the revision the adapter was trained on ({rev})")
    return m


def tokenizer():
    """The adapter's own copy of the tokenizer. kev loads the base's, but what that gives depends on the library: the
    base's file splits words with [\\p{L}\\p{M}]+, transformers 5.17.0 (kev's lock file) replaces that by \\p{L}+, and
    5.27.1 keeps it. The two differ on Hindi, Thai, Arabic and any other text with combining marks. The copy was saved
    when the model was trained, has \\p{L}+, and reads the same under every version. KEV_TOKENIZER=base loads the base's
    as kev does: under 5.17.0 the two agree (tokens_ref.py on tricky.py's requests)."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(BASE if os.environ.get("KEV_TOKENIZER") == "base" else BUNDLE)


def prepare(tok, request):
    """What kev/serve.py does with a request before the model sees it: SystemOneRequest, prepare_request, to_record,
    admit. Same return value as dq.prepare; raises ValueError where the release answers 422."""
    km, ka = runtime()
    if not isinstance(request, dict): raise ValueError("Request must be a JSON object")
    record, m = ka.to_record(ka.prepare_request(ka.SystemOneRequest(**request)))     # pydantic's ValidationError is a ValueError
    enc = km.encode(tok, record, max_state=km.SERVE_MAX_STATE, max_branch=km.SERVE_MAX_BRANCH, strict=True)
    state, state_pos, branches = km.rows_of(enc)
    assert all(state_pos + b["pos"] == list(range(len(state) + len(b["ids"]))) for b in branches)
    return enc, state, branches, m


def merge(model):
    """Fold the adapter into `model` (the float32 text trunk), in place. Every adapter tensor must be used, and
    anything about the adapter that plain W + scale B A does not describe is refused. Returns the merged names."""
    import torch
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(BUNDLE, "adapter_config.json")))
    odd = [k for k in ("use_dora", "use_rslora", "use_qalora", "use_bdlora", "lora_bias", "fan_in_fan_out", "alpha_pattern", "rank_pattern",
                       "modules_to_save", "trainable_token_indices", "layer_replication", "target_parameters") if cfg.get(k)]
    if cfg["peft_type"] != "LORA" or cfg.get("bias", "none") != "none" or odd: raise SystemExit(f"adapter_config.json: not a plain LoRA ({odd})")
    scale, lora = cfg["lora_alpha"] / cfg["r"], load_file(os.path.join(BUNDLE, "adapter_model.safetensors")); done = []
    with torch.no_grad():
        for k in sorted(k for k in lora if k.endswith(".lora_A.weight")):
            name = k.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
            a, b = lora.pop(k).float(), lora.pop(k.replace("lora_A", "lora_B")).float()
            w = model.get_submodule(name).weight
            assert w.dtype == torch.float32 and a.shape[0] == cfg["r"] == b.shape[1], name
            w.add_((b @ a) * scale); done.append(name + ".weight")
    if lora: raise SystemExit(f"adapter tensors that no layer took: {sorted(lora)[:3]} ...")
    return done


def load():
    """(merged float32 text trunk, pointer head, temperature)"""
    import torch
    from transformers import AutoModelForCausalLM
    km, _ = runtime(); m = meta()
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).model.eval()
    merge(model)
    head = km.PointerHead(model.config.hidden_size, m["head_dim"]).float().eval(); head.load_state_dict(m["head"], strict=True)
    return model, head, float(m.get("temperature", 1.0))      # the temperature is applied by the caller, not by head


def decider(m=None):
    """The "decider" entry of a model file's `arch`."""
    m = m or meta(); km, _ = runtime()
    return {"head_dim": m["head_dim"], "temperature": float(m.get("temperature", 1.0)), "option_isolation": False, "request_rules": "kev",
            "max_state_tokens": km.SERVE_MAX_STATE, "max_row_tokens": km.SERVE_MAX_BRANCH}


if __name__ == "__main__":
    from transformers import AutoConfig
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    tokenizer().backend_tokenizer.save(os.path.join(out, "tokenizer.json"))
    json.dump({**AutoConfig.from_pretrained(BASE).get_text_config().to_dict(), "decider": decider()}, open(os.path.join(out, "config.json"), "w"), indent=1)
    print("wrote", out)
