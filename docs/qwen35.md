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
| `strands` | causal | one or more branched sequences | pointer head behind a layer norm |
| `decider` | causal | one branched sequence | vocabulary rows (option letters) |
| `intern` | causal | one chain, every question in it | vocabulary rows (answer symbols) |
| `sensenova` | every row sees every row | one chain a question | a head of 255 rows of its own |
| `d3` | every row sees every row, or causal, as the release says | one chain a question | a head of 255 rows of its own |
| `h2o` | every row sees every row | one chain a question, some read twice | vocabulary rows (option letters), and the hidden state at four depths |

- **Branched** means the state once, then every question continuing from its
  end. On a backend without branches the same request runs as one causal chain
  a question; `Model::branches` hides the difference.
- **A head of its own** is appended to the embedding table when the file is
  loaded, so no backend knows of it.
- **Full attention** takes one chain at a time and needs ABI feature bit 5 at
  the blocks and whole-forward levels.
- **The hidden state at some depths** (`Use::taps`) comes back beside the
  logits from `Model::forward_tapped`; at the whole-forward level that needs
  ABI feature bit 7.

## Adding a model on this trunk

Write the prompt, the settings and the answer; pick a `Use`. Add the family to
the table above and a case to `tests/qwen35_graph.rs`, which holds every level
to the stages level, one branched pass to one chain a branch, and the refusal
on a backend that lacks something. Only a model whose layers compute something
new needs `graph.rs` changed, and then with a field of `Use`, not a copy.

A number too large for a 64-bit float (`1e400`) is refused by some releases and
written into the prompt as `inf` or `Infinity` by others. Each family does what
its own release does; the two last requests of `calib/edge_requests.py` check it.

## Which tokenizer

The Qwen3.5 `tokenizer.json` keeps combining marks inside a word
(`[\p{L}\p{M}]+`). transformers 5.0 to 5.17 ignore that and build their own
splitter without `\p{M}`; 5.19 and later load the file with a class of its own
and follow it. On one Hindi and one Thai sentence that is 31 and 16 tokens
against 19 and 6. So the right tokens depend on the version a release pins,
and `Tokenizer::split_as_qwen2` gives the older ones:

| Family | The file has `\p{M}` | The release runs on | `gds` uses |
|---|---|---|---|
| Decider-4B | no | 5.16.1 | the file |
| kev | no (the adapter's copy; its base's has) | 5.17.0 (its lock file) | the adapter's file |
| decider-2b | no | any 5 | the older split (the same) |
| strands-decider | no | 5.15 or later | the file |
| Intern-Decision | yes | 5.14.1 | the older split |
| h2o-lightning | yes | 5.19.0, from a folder naming no model class | the file |
| SenseNova-Decision | yes | 5.13.1 | the older split |
| d3 | yes | 5.17.0 | the older split, and the tokens only `tokenizer_config.json` lists (`with_added_tokens`) |

Measured with transformers 5.7.0, 5.13.1, 5.14.1, 5.17.0, 5.19.0 and 5.27.1; two
requests of `calib/edge_requests.py` hold each family to its release's own code.
