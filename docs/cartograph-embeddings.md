# Embedding model comparison

Measured on the graph published to `cartograph-data` on 2026-12-10: 30,275 nodes.
Each node is embedded the way the index does it (`label`, source path, and at most
240 characters of signature). The 20 questions are in
`graphify/cartograph_embed_bench.py`. None of them contains the symbol name.
A hit is the expected symbol, in the expected file, inside the brute-force top 10.

Recall@10 is the overlap between the in-repo HNSW and a brute-force scan of the
same vectors, on a fixed sample of 1,500 nodes and 60 probe vectors. It measures
the index, not the model. Sizes are the fastembed ONNX packages.

| | bge-small-en-v1.5 | jina-embeddings-v2-base-code |
| --- | --- | --- |
| Fastembed id | `BAAI/bge-small-en-v1.5` | `jinaai/jina-embeddings-v2-base-code` |
| Dimensions | 384 | 768 |
| Download | 0.067 GB | 0.64 GB |
| Embed 30,275 nodes | 128 s | 442 s |
| HNSW build, 1,500 nodes | 0.87 s | 0.87 s |
| Recall@10 vs brute force | 0.995 | 0.998 |
| Task hit@10 | 6 / 20 | 10 / 20 |
| Mean reciprocal rank | 0.167 | 0.240 |

bge-small missed `record_tool_call`, `redact`, `session_report`, `semantic_hits`,
`detect_changes`, `hosted_tool_specs`, `register_repositories`, `build_city`,
`fetch_remote_graph`, `check_graph`, `install_clients`, `start_scheduler`,
`hybrid_hits`, and `file_signal`.

The code model missed `record_tool_call`, `redact`, `detect_changes`,
`export_static`, `check_graph`, `install_clients`, `start_scheduler`,
`hybrid_hits`, `file_signal`, and `make_routes`.

The code model finds more of these questions. It is also about ten times larger
and about three times slower to build, and both models still miss half the
questions because the stored text is only the symbol and its file. That is not
a clear enough gain to make the 0.64 GB model the default.

`BAAI/bge-small-en-v1.5` stays the default when `fastembed` is installed.
Set `CARTOGRAPH_EMBED_MODEL=jinaai/jina-embeddings-v2-base-code` to use the
code model. Without `fastembed`, search stays on the trigram vectors.

Re-run that short-text comparison with the published graph, or any `graph.json`:

```bash
pip install fastembed
python -m graphify.cartograph_embed_bench graphify-out/graph.json
```

## Hybrid retrieval

The short text above is why both models miss at least half the questions.
The index now stores, for each symbol, one document: kind, name, qualified
name, signature, docstring or leading comment, the body excerpt (the first
20 lines after the signature and docstring, capped at 600 characters), the
repo-relative path, and up to five caller names and five callee names.
CamelCase and snake_case identifiers in that text are also split into words.
Rationale nodes are not separate rows; their text is attached to the symbol
they explain. File nodes are omitted because every symbol already carries
its path.

Search fuses two ranked lists with reciprocal rank fusion (k = 60): SQLite
FTS5 BM25 over that document, and usearch HNSW over the bge-small embedding
of the same document. Each list contributes its top 50. A query of 48
characters or fewer also adds label-fragment hits, so a short name still
resolves. `graphify_find` with `semantic` true, `graphify_similar`, and
`recall` use this. Tool names and the published input schemas are unchanged.
`graphify_find` accepts an optional `mode` of `ann`, `bm25`, `hybrid`, or
`hybrid_rerank` when a caller sends it; the default semantic mode is hybrid.

`Xenova/ms-marco-MiniLM-L-6-v2` can rerank the fused top 50. It is off
unless `CARTOGRAPH_RERANK=1` (or `mode` is `hybrid_rerank`). On this run it
was slower and did not raise hit@10, so it stays off.

Measured on the same published graph (30,275 nodes, `built_at_commit`
`0cc323d8`, source excerpts read from that commit so line numbers match).
21,909 documents were indexed. A hit is the expected symbol in the expected
file inside the top 10. Brute-force rows score cosine against every vector,
which is how the table above was scored. The other rows are what the server
returns: usearch for ANN, FTS5 for BM25, and the fusion of the two top-50
lists for hybrid. Latency is the median and 95th percentile of five passes
over the 20 questions after three warmups, on one warm process. The
brute-force baseline reproduces the earlier 6 / 20 and MRR 0.167, including
the same misses.

| | hit@10 | MRR | p50 | p95 | index build |
| --- | --- | --- | --- | --- | --- |
| old bge-small, brute force | 6 / 20 | 0.167 | not timed | not timed | 155 s |
| old bge-small, usearch | 5 / 20 | 0.150 | 4.2 ms | 5.7 ms | 155 s |
| rich text, brute force | 14 / 20 | 0.458 | not timed | not timed | 1,809 s |
| rich text, usearch | 11 / 20 | 0.373 | 3.6 ms | 4.5 ms | 1,809 s |
| BM25 | 16 / 20 | 0.507 | 5.8 ms | 16.7 ms | 5.0 s |
| hybrid | 16 / 20 | 0.519 | 10.3 ms | 21.2 ms | 1,810 s |
| hybrid + rerank | 15 / 20 | 0.525 | 2,007 ms | 2,375 ms | same index |

Hybrid misses `redact`, `build_city`, `export_static`, and `start_scheduler`.
The 1,810 s build is 4.5 s to assemble documents, 1,803 s to embed them,
1.8 s to build usearch, and 0.5 s to build FTS. The process sat at about
four CPU cores. Query latency for hybrid, rerank excluded, is under 50 ms
at the 95th percentile.

Refreshing an existing index re-embeds only documents whose content hash
changed, then deletes and inserts those keys in usearch and those rows in
FTS.

| | time | documents embedded |
| --- | --- | --- |
| full rebuild | 1,810 s | 21,909 |
| no change | 4.83 s | 0 |
| one file (`graphify/cartograph_ann.py`, 34 documents) | 6.85 s | 34 |

The one-file edit inserted a comment into `node_text`, which shifted the
text under later line numbers in that file, so 34 documents changed. The
file was restored afterward. The no-change pass only re-reads sources and
compares hashes.

The daily workflow restores `.cartograph/ann` from `actions/cache` (and, on
a cache miss, from `ann/` on `cartograph-data`) before `cartograph refresh`,
then copies the index back into the published tree. The embedding model
cache is `FASTEMBED_CACHE_PATH` under the workspace, also cached. The first
run still pays the full embed. Later runs take the no-change or one-file path.

```bash
pip install fastembed usearch
python -m graphify.cartograph_embed_bench graph.json --hybrid --root /path/to/source
```
