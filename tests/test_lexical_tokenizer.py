"""
tests/test_lexical_tokenizer.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests and microsecond latency benchmarks for FastLexicalTokenizer.
"""

import time
import pytest
from ursinas_core.lexical.tokenizer import (
    FastLexicalTokenizer,
    TokenizedDocument,
    hash_token,
)


def test_exact_identifier_retention():
    """Verify that technical SKUs, error codes, and dotted/hyphenated identifiers are preserved."""
    tokenizer = FastLexicalTokenizer()

    query1 = "Return error code 404-X."
    tokens1 = tokenizer.tokenize(query1)
    assert "404-x" in tokens1
    assert "return" in tokens1
    assert "error" in tokens1
    assert "code" in tokens1

    query2 = "Hardware failure on TX-8900-REV2 with firmware v2.1.0"
    tokens2 = tokenizer.tokenize(query2)
    assert "tx-8900-rev2" in tokens2
    assert "v2.1.0" in tokens2
    assert "hardware" in tokens2
    assert "failure" in tokens2
    assert "firmware" in tokens2

    query3 = "Triggered NullPointerException in OrderService.java at line 142"
    tokens3 = tokenizer.tokenize(query3)
    assert "nullpointerexception" in tokens3
    assert "orderservice.java" in tokens3
    assert "142" in tokens3


def test_stopword_removal():
    """Verify that common English grammatical words are removed while preserving technical terms."""
    tokenizer = FastLexicalTokenizer()

    text = "The dog chewed on the power cord and it was not able to turn on"
    doc = tokenizer.analyze(text)

    # Common words 'the', 'on', 'and', 'it', 'was', 'not', 'to' are in DEFAULT_STOPWORDS
    for sw in ["the", "on", "and", "it", "was", "not", "to"]:
        assert sw not in doc.tokens

    # Content words must be retained
    assert "dog" in doc.tokens
    assert "chewed" in doc.tokens
    assert "power" in doc.tokens
    assert "cord" in doc.tokens
    assert "turn" in doc.tokens

    # Verify doc_len matches filtered count and raw_token_count matches unfiltered count
    assert doc.doc_len == len(doc.tokens)
    assert doc.raw_token_count > doc.doc_len


def test_token_hash_determinism_and_type():
    """Verify that hash_token produces deterministic 64-bit unsigned integers."""
    h1 = hash_token("404-x")
    h2 = hash_token("404-x")
    h3 = hash_token("tx-8900-rev2")

    assert h1 == h2, "Hash must be bitwise deterministic"
    assert h1 != h3, "Distinct tokens should yield distinct hashes"
    assert isinstance(h1, int)
    assert 0 <= h1 < (1 << 64), "Hash must fit within an unsigned 64-bit integer"


def test_term_frequency_accounting():
    """Verify term frequency map counts duplicate tokens correctly."""
    tokenizer = FastLexicalTokenizer()

    text = "error error failure error bug"
    doc = tokenizer.analyze(text)

    error_hash = hash_token("error")
    failure_hash = hash_token("failure")
    bug_hash = hash_token("bug")

    assert doc.term_frequencies[error_hash] == 3
    assert doc.term_frequencies[failure_hash] == 1
    assert doc.term_frequencies[bug_hash] == 1
    assert doc.doc_len == 5


def test_edge_cases():
    """Verify robust handling of empty strings, pure punctuation, and strange whitespace."""
    tokenizer = FastLexicalTokenizer()

    # Empty string
    doc_empty = tokenizer.analyze("")
    assert doc_empty.tokens == []
    assert doc_empty.token_hashes == []
    assert doc_empty.term_frequencies == {}
    assert doc_empty.doc_len == 0
    assert doc_empty.raw_token_count == 0

    # Whitespace only
    doc_ws = tokenizer.analyze("   \t\n   ")
    assert doc_ws.doc_len == 0

    # Pure punctuation
    doc_punct = tokenizer.analyze("!@#$%^&*()_+={}[]|\\:;\"'<>,.?/")
    assert doc_punct.doc_len == 0

    # Trailing and leading dots/dashes
    doc_symbols = tokenizer.analyze("...404-X---")
    assert "404-x" in doc_symbols.tokens


def test_speed_benchmark_sub_01ms():
    """Benchmark: Verify tokenizer executes in under 0.1ms per query on CPU."""
    tokenizer = FastLexicalTokenizer()

    test_queries = [
        "Return error code 404-X for replacement item TX-8900-REV2",
        "My dog chewed the power cord and now it won't turn on warranty coverage",
        "NullPointerException in OrderService.java:142 after deployment v3.2",
        "Refund policy on opened digital goods purchased during black friday sale",
        "Status of shipment tracking id TRK-99042-US with expedited delivery",
    ]

    # Warmup
    for q in test_queries:
        _ = tokenizer.analyze(q)

    # Measure 5,000 iterations (1,000 of each query)
    iterations = 1000
    start = time.perf_counter()
    for _ in range(iterations):
        for q in test_queries:
            _ = tokenizer.analyze(q)
    total_time = time.perf_counter() - start

    total_queries = iterations * len(test_queries)
    avg_latency_ms = (total_time / total_queries) * 1000.0
    throughput_qps = total_queries / total_time

    print(f"\n[BENCHMARK] Total: {total_queries} queries in {total_time:.4f}s")
    print(f"[BENCHMARK] Average Latency: {avg_latency_ms:.5f} ms/query")
    print(f"[BENCHMARK] Throughput: {throughput_qps:.1f} queries/sec")

    # Hard SLA: Must be strictly under 0.1ms per query (i.e. > 10,000 QPS)
    assert avg_latency_ms < 0.1, f"Latency {avg_latency_ms:.4f}ms exceeds 0.1ms SLA!"
