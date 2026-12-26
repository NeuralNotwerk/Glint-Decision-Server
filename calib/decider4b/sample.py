"""A fixed evaluation sample from a request file: every purpose covered, claim requests kept in their pairs.

  sample.py REQUESTS.jsonl TOKENS_REF.jsonl OUT.jsonl [CLAIM_PAIRS=70] [SOFT_FAIL=40]

Requests the release refuses (TOKENS_REF marks them) are left out. Of `claim_verify` the given number of pairs and of
`soft_fail_check` the given number of requests are taken, evenly spaced in id order; every other purpose is taken whole."""
import sys, json, collections
rows = [json.loads(l) for l in open(sys.argv[1])]
refused = {r["id"] for r in map(json.loads, open(sys.argv[2])) if "refused" in r}
n_pairs = int(sys.argv[4]) if len(sys.argv) > 4 else 70; n_soft = int(sys.argv[5]) if len(sys.argv) > 5 else 40
spaced = lambda v, n: [v[i * (len(v) - 1) // max(n - 1, 1)] for i in range(min(n, len(v)))]
rows = [r for r in rows if r["id"] not in refused]
pairs = collections.defaultdict(list)
for r in rows:
    if r["purpose"] == "claim_verify": pairs[r["pair"]].append(r["id"])
keep = {i for p in spaced(sorted(k for k, v in pairs.items() if len(v) == 2), n_pairs) for i in pairs[p]}
keep |= set(spaced(sorted(r["id"] for r in rows if r["purpose"] == "soft_fail_check"), n_soft))
keep |= {r["id"] for r in rows if r["purpose"] not in ("claim_verify", "soft_fail_check")}
out = [r for r in rows if r["id"] in keep]
with open(sys.argv[3], "w") as f:
    for r in out: f.write(json.dumps(r) + "\n")
print(len(out), "requests", dict(collections.Counter(r["purpose"] for r in out)))
