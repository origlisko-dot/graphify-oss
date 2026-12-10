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

Re-run with the published graph, or any `graph.json`:

```bash
pip install fastembed
python -m graphify.cartograph_embed_bench graphify-out/graph.json
```
