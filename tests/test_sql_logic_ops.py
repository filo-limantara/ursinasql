"""Phase 4: Extended Logic & Similarity tests — EQUIVALENT WITH, IMPLIES, SIMILARITY(), COSINE_SIMILARITY()
"""
import pytest
import torch
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ursina_sql.executor import URSINASQLContext, URSINASQLConnection

class TestEquivalentWith:
    def test_execute_equivalent_with(self):
        ctx = URSINASQLContext()
        ctx.register("src", torch.randn(10, 2))
        conn = URSINASQLConnection(ctx)
        
        sql = "SELECT CAST(src AS STRUCT(a[1], b[1])) WHERE src.a EQUIVALENT WITH src.b"
        res = conn.execute(sql).fetchdf()
        assert res is not None

class TestImplies:
    def test_execute_implies(self):
        ctx = URSINASQLContext()
        # IMPLIES uses bitwise logic (~a | b) so we need boolean/integer tensors
        ctx.register("src", torch.randint(0, 2, (10, 2)))
        conn = URSINASQLConnection(ctx)
        
        sql = "SELECT CAST(src AS STRUCT(a[1], b[1])) WHERE src.a IMPLIES src.b"
        res = conn.execute(sql).fetchdf()
        assert res is not None

class TestSimilarityFunc:
    def test_execute_similarity(self):
        ctx = URSINASQLContext()
        ctx.register("src", torch.randn(10, 2))
        conn = URSINASQLConnection(ctx)
        
        sql = "SELECT SIMILARITY(src.a, src.b, 'i,j->i') FROM CAST(src AS STRUCT(a[1], b[1]))"
        res = conn.execute(sql).fetchdf()
        assert res is not None

class TestCosineSimilarityFunc:
    def test_execute_cosine_similarity(self):
        ctx = URSINASQLContext()
        ctx.register("src", torch.randn(10, 2))
        conn = URSINASQLConnection(ctx)
        
        sql = "SELECT COSINE_SIMILARITY(src.a, src.b) FROM CAST(src AS STRUCT(a[1], b[1]))"
        res = conn.execute(sql).fetchdf()
        assert res is not None
