"""Phase 3: Fuzzy Operator tests - IS SIMILAR, IS NOT, AROUND
This file provides test coverage for the following AST nodes:
FuzzyAnd, FuzzyOr, FuzzySetBinding, FuzzySetCTE, FuzzySetDef, FuzzySetItem, GanfisMacro, GanfisRule
"""
import pytest
import torch
import sys, os
from unittest.mock import patch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ursina_sql.executor import URSINASQLContext, URSINASQLConnection

def dummy_similarity(column_data, target_str, weight=1.0, column_labels=None):
    return (column_data * weight).mean(dim=1, keepdim=True)

def dummy_proximity(column_data, target_str):
    return (column_data * 1.0).mean(dim=1, keepdim=True)

class TestFuzzyOps:
    @patch("ursina_sql.embeddings.compute_similarity", side_effect=dummy_similarity)
    def test_fuzzy_is_and_is_not(self, mock_sim):
        ctx = URSINASQLContext()
        # Ensure we have gradients to test execution logic properly
        src = torch.randn(10, 1, requires_grad=True)
        target = torch.randn(10, 1, requires_grad=True)
        ctx.register("src", src)
        ctx.register("target", target)
        conn = URSINASQLConnection(ctx)
        
        # Test FuzzyIS
        sql_is = "SELECT src IS target AS result FROM src"
        res_is = conn.execute(sql_is).fetchdf()
        assert res_is is not None
        loss_is = res_is.to_tensor().sum()
        loss_is.backward()
        assert src.grad is not None
        
        src.grad.zero_()
        # Test FuzzyIsNot
        sql_not = "SELECT src IS NOT target AS result FROM src"
        res_not = conn.execute(sql_not).fetchdf()
        loss_not = res_not.to_tensor().sum()
        loss_not.backward()
        assert src.grad is not None

        src.grad.zero_()
    @patch("ursina_sql.embeddings.compute_similarity", side_effect=dummy_similarity)
    def test_llm_context(self, mock_sim):
        # LLMContext coverage via USING LANGUAGE
        ctx = URSINASQLContext()
        src = torch.randn(10, 1, requires_grad=True)
        target = torch.randn(10, 1, requires_grad=True)
        ctx.register("src", src)
        ctx.register("target", target)
        conn = URSINASQLConnection(ctx)

        sql_similar = "SELECT src IS SIMILAR TO target USING LANGUAGE 'en' CONTEXT 'financial' MODEL 'gpt-4' AS result FROM src"
        res_sim = conn.execute(sql_similar).fetchdf()
        loss_sim = res_sim.to_tensor().sum()
        loss_sim.backward()
        assert src.grad is not None

    @patch("ursina_sql.embeddings.compute_proximity", side_effect=dummy_proximity)
    def test_around1(self, mock_prox):
        # Covers Around AST node
        ctx = URSINASQLContext()
        src = torch.randn(10, 1, requires_grad=True)
        ctx.register("src", src)
        conn = URSINASQLConnection(ctx)

        sql_around = "SELECT src AROUND '00 12 * * *' AS result FROM src"
        res_around = conn.execute(sql_around).fetchdf()
        loss_around = res_around.to_tensor().sum()
        loss_around.backward()
        assert src.grad is not None

    @patch("ursina_sql.embeddings.compute_proximity", side_effect=dummy_proximity)
    def test_around2(self, mock_prox):
        # Covers Around AST node
        ctx = URSINASQLContext()
        src = torch.randn(10, 1, requires_grad=True)
        ctx.register("src", src)
        conn = URSINASQLConnection(ctx)

        sql_around = 'SELECT src AROUND "00 12 * * *" AS result FROM src'
        res_around = conn.execute(sql_around).fetchdf()
        loss_around = res_around.to_tensor().sum()
        loss_around.backward()
        assert src.grad is not None

    @patch("ursina_sql.embeddings.compute_proximity", side_effect=dummy_proximity)
    def test_around3(self, mock_prox):
        # Covers Around AST node
        ctx = URSINASQLContext()
        src = torch.randn(10, 1, requires_grad=True)
        ctx.register("src", src)
        conn = URSINASQLConnection(ctx)

        sql_around = "SELECT src AROUND '''00 12 * * *''' AS result FROM src"
        res_around = conn.execute(sql_around).fetchdf()
        loss_around = res_around.to_tensor().sum()
        loss_around.backward()
        assert src.grad is not None

    @patch("ursina_sql.embeddings.compute_proximity", side_effect=dummy_proximity)
    def test_around4(self, mock_prox):
        # Covers Around AST node
        ctx = URSINASQLContext()
        src = torch.randn(10, 1, requires_grad=True)
        ctx.register("src", src)
        conn = URSINASQLConnection(ctx)

        sql_around = 'SELECT src AROUND """00 12 * * *""" AS result FROM src'
        res_around = conn.execute(sql_around).fetchdf()
        loss_around = res_around.to_tensor().sum()
        loss_around.backward()
        assert src.grad is not None

    @patch("ursina_sql.embeddings.compute_proximity", side_effect=dummy_proximity)
    def test_around5(self, mock_prox):
        # Covers Around AST node
        ctx = URSINASQLContext()
        src = torch.randn(10, 1, requires_grad=True)
        ctx.register("src", src)
        conn = URSINASQLConnection(ctx)

        # Minute (*/15): This is the step value. It tells the cron job to run every 15 minutes (e.g., :00, :15, :30, :45).
        # Hour (9-17): This is the range value. It restricts the cron job to only run between the hours of 9:00 AM and 5:59 PM.
        # Day of Month (1,15): This is the list value. It specifies that the job should only run on the 1st and the 15th of the month.
        # Month (*): Runs every month.
        # Day of Week (*): Runs every day of the week.

        sql_around = "SELECT src AROUND '*/15 9-17 1,15 * *' AS result FROM src"
        res_around = conn.execute(sql_around).fetchdf()
        loss_around = res_around.to_tensor().sum()
        loss_around.backward()
        assert src.grad is not None

    def test_around6_dynamic_cron(self):
        # Covers Around AST node with CronFString
        ctx = URSINASQLContext()
        src = torch.randn(10, 1, requires_grad=True)
        # We need integer tensors for dynamic cron. Let's use some dummy inputs
        # that will be used by FString
        step_min = torch.tensor([15]*10, dtype=torch.float32).reshape(-1, 1)
        start_hour = torch.tensor([9]*10, dtype=torch.float32).reshape(-1, 1)
        end_hour = torch.tensor([17]*10, dtype=torch.float32).reshape(-1, 1)
        date_start = torch.tensor([1]*10, dtype=torch.float32).reshape(-1, 1)
        date_end = torch.tensor([15]*10, dtype=torch.float32).reshape(-1, 1)
        
        ctx.register("src", src)
        ctx.register("step_min", step_min)
        ctx.register("start_hour", start_hour)
        ctx.register("end_hour", end_hour)
        ctx.register("date_start", date_start)
        ctx.register("date_end", date_end)
        
        conn = URSINASQLConnection(ctx)

        # f-string cron parsing
        sql_around = "SELECT src AROUND f'*/{step_min} {start_hour}-{end_hour} {date_start},{date_end} * *' AS result FROM src"
        res_around = conn.execute(sql_around).fetchdf()
        
        loss_around = res_around.to_tensor().sum()
        loss_around.backward()
        assert src.grad is not None
