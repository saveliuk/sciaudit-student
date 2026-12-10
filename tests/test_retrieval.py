from src.retrieval import retrieve


def test_retrieval_returns_the_block_that_contains_the_number():
    blocks = [
        {"bid": "b001", "text": "The introduction discusses motivation and related benchmarks.", "page": 1},
        {"bid": "b002", "text": "On Dataset A, Method Z reaches 82.0% accuracy.", "page": 4},
        {"bid": "b003", "text": "We thank the reviewers for their comments.", "page": 8},
    ]
    ranked = retrieve(blocks, "Method Z reaches 82.0% accuracy on Dataset A.", k=2)
    assert ranked[0]["bid"] == "b002"
    assert all(item["bid"] in {"b001", "b002", "b003"} for item in ranked)
