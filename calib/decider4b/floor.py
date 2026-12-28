"""How far correct runs of the same model sit from each other: the controls an answer hold is set from.

  floor.py THREADS REQUESTS.jsonl OUT.jsonl float bf16                 the release in bfloat16 against its float32 answers (ref.py)
  floor.py THREADS REQUESTS.jsonl OUT.jsonl CONFIGS.json:NAME NOISE    the integer simulation with the embedding's and every norm's
                                                                       output moved by the relative amount NOISE, against evalq.py's
1e-7 is about one float32 step, 3e-4 about float16 rounding. bf16 runs the release's modules in bfloat16; where this CPU
is more than three times slower at that than at float32, it rounds every module's output to bfloat16 instead (the
weights already are), which leaves the arithmetic inside a module in float32: a lower bound. The log says which ran."""
import sys, os, json, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq
threads, src, out, what, amount = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
rows = dq.read_rows(src); dec = dq.Decider(threads); torch.manual_seed(1); model = dec.model
if what == "float":
    assert amount == "bf16"; body = getattr(dec, "full", model); probe = min(rows, key=lambda r: len(json.dumps(r["request"])))["request"]
    def timed(): t = time.time(); dec.answer(probe); return time.time() - t
    timed(); a = timed()
    def cast(t):                                       # parameters only: the rotary frequencies stay float32, as from_pretrained keeps them
        for p in body.parameters(): p.data = p.data.to(t)
    cast(torch.bfloat16)
    try: b = timed()
    except RuntimeError as e: print("bfloat16 modules do not run here:", e); b = float("inf")
    if b > 3 * a:
        cast(torch.float32); leaves = [m for m in body.modules() if not list(m.children())]
        for m in leaves: m.register_forward_hook(lambda m, i, o: o.to(torch.bfloat16).to(o.dtype) if torch.is_tensor(o) and o.is_floating_point() else o)
        print(f"bfloat16 {b:.1f} s against {a:.1f} s: outputs of {len(leaves)} modules rounded to bfloat16 instead", flush=True)
    else: print(f"the release's modules in bfloat16 ({b:.1f} s against {a:.1f} s)", flush=True)
else:
    path, name = what.rsplit(":", 1); q, groups = dq.wrap(dec); dq.install(q, groups, json.load(open(path))[name]); eps = float(amount)
    hit = [m for n, m in model.named_modules() if "norm" in type(m).__name__.lower() or n.endswith("embed_tokens")]; assert len(hit) > 1
    for m in hit: m.register_forward_hook(lambda m, i, o: o * (1 + eps * torch.randn_like(o)))
    print(f"{len(hit)} outputs moved by {eps}", flush=True)
dq.answer_all(dec, rows, out, log="floor"); print("done")
