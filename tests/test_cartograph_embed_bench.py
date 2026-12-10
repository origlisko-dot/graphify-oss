"""Scoring for the embedding comparison. Models are not downloaded here."""

from graphify.cartograph_ann import CODE_EMBED_MODEL, DEFAULT_EMBED_MODEL
from graphify.cartograph_embed_bench import QUERIES, hits_at_k, missing_targets, reciprocal_rank


def test_there_are_twenty_hand_written_queries():
    assert len(QUERIES) == 20
    assert len({item["query"] for item in QUERIES}) == 20
    for item in QUERIES:
        # The question must not hand the model the symbol name.
        for label in item["labels"]:
            assert label.replace("_", " ") not in item["query"]
            assert label not in item["query"]
    assert DEFAULT_EMBED_MODEL == "BAAI/bge-small-en-v1.5"
    assert CODE_EMBED_MODEL == "jinaai/jina-embeddings-v2-base-code"


def test_a_hit_requires_the_file_and_the_symbol():
    files = ["graphify/cartograph.py", "graphify/other.py"]
    labels = ["detect_changes", "detect_changes"]
    query = {"file": "graphify/cartograph.py", "labels": ["detect_changes"]}
    assert hits_at_k([0], files, labels, query)
    assert not hits_at_k([1], files, labels, query)
    assert reciprocal_rank([1, 0], files, labels, query) == 0.5


def test_missing_targets_names_the_absent_symbol():
    assert missing_targets(["graphify/cartograph.py"], ["detect_changes"])
