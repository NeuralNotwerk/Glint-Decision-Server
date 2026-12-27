# The Qwen3.5 text trunk, shared by several families

`src/family/qwen35/` is one implementation of `Qwen3_5TextModel` for every
decision model built on it. It is not a family. `graph.rs` loads a d1q
container, drives a backend at the stages, blocks or whole-forward level and
says what a backend lacks; `tokenizer.rs` loads a release's tokenizer; `mod.rs`
has the softmax. `docs/decider4b.md` describes the layers and which parts are
integer.

A size is read from the model's own configuration (`Spec`): width, layer
count and order, head counts, and the shape of the gated delta net. 0.8B, 2B
and 4B models need no code of their own.

A family states how it uses the trunk in one `Use`:

| Family | Attention | One request is | Read by |
|---|---|---|---|
| `decider4b` (Decider-4B, kev) | causal | one branched sequence | pointer head |
| `decider` | causal | one branched sequence | vocabulary rows (option letters) |
| `sensenova` | every row sees every row | one chain a question | a head of 255 rows of its own |
| `d3` | every row sees every row, or causal, as the release says | one chain a question | a head of 255 rows of its own |

- **Branched** means the state once, then every question continuing from its
  end. On a backend without branches the same request runs as one causal chain
  a question; `Model::branches` hides the difference.
- **A head of its own** is appended to the embedding table when the file is
  loaded, so no backend knows of it.
- **Full attention** takes one chain at a time and needs ABI feature bit 5 at
  the blocks and whole-forward levels.

## Adding a model on this trunk

Write the prompt, the settings and the answer; pick a `Use`. Add the family to
the table above and a case to `tests/qwen35_graph.rs`, which holds every level
to the stages level, one branched pass to one chain a branch, and the refusal
on a backend that lacks something. Only a model whose layers compute something
new needs `graph.rs` changed, and then with a field of `Use`, not a copy.

A number too large for a 64-bit float (`1e400`) is refused by some releases and
written into the prompt as `inf` or `Infinity` by others. Each family does what
its own release does; the two last requests of `calib/edge_requests.py` check it.
