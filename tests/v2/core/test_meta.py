"""Tests for META-1 through META-5 catalog methods."""
import pytest
import pandas as pd
import torch
from pathlib import Path

import os
os.environ["DSQL_ALLOW_PICKLE"] = "1"

from dsql_storage import Catalog


NORTHWIND = Path(__file__).parent.parent / "northwind_data"


class TestInfo:
    """META-1: File metadata."""

    def test_info_file_backed(self):
        cat = Catalog(NORTHWIND)
        info = cat.info("products")
        assert info["name"] == "products"
        assert info["is_table"] is True
        assert info["size"] > 0
        assert info["format"] in ("csv", "pkl")
        assert info["created"] is not None
        assert info["modified"] is not None
        assert info["path"] is not None

    def test_info_in_memory(self):
        cat = Catalog(NORTHWIND)
        cat.register("mem_table", pd.DataFrame({"a": [1, 2]}))
        info = cat.info("mem_table")
        assert info["name"] == "mem_table"
        assert info["format"] == "memory"
        assert info["size"] is None


class TestDescribe:
    """META-2 + META-4 + META-5: Table introspection with sidecar."""

    def test_describe_columns(self):
        cat = Catalog(NORTHWIND)
        desc = cat.describe("products")
        assert desc["row_count"] > 0
        assert desc["col_count"] > 0
        assert len(desc["columns"]) == desc["col_count"]
        # Each column should have name, dtype, nulls, uniques
        col = desc["columns"][0]
        assert "name" in col
        assert "dtype" in col
        assert "nulls" in col
        assert "uniques" in col

    def test_describe_memory_estimate(self):
        """META-5: estimated_memory_bytes should be present and positive."""
        cat = Catalog(NORTHWIND)
        desc = cat.describe("products")
        assert "estimated_memory_bytes" in desc
        assert desc["estimated_memory_bytes"] > 0

    def test_describe_in_memory(self):
        cat = Catalog(NORTHWIND)
        cat.register("mem", pd.DataFrame({"x": [1.0, 2.0], "y": ["a", "b"]}))
        desc = cat.describe("mem")
        assert desc["row_count"] == 2
        assert desc["col_count"] == 2

    def test_describe_generates_sidecar(self, tmp_path):
        """META-4: First describe() should create a _schema.json sidecar."""
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
        csv_path = tmp_path / "test_table.csv"
        df.to_csv(csv_path, index=False)

        cat = Catalog(tmp_path)
        cat.describe("test_table")

        sidecar = tmp_path / "_test_table_schema.json"
        assert sidecar.exists(), "Sidecar should be generated on first describe()"


class TestHead:
    """META-3: Table head preview."""

    def test_head_default(self):
        cat = Catalog(NORTHWIND)
        rows = cat.head("products")
        assert isinstance(rows, list)
        assert len(rows) <= 5
        assert isinstance(rows[0], dict)

    def test_head_custom_n(self):
        cat = Catalog(NORTHWIND)
        rows = cat.head("products", n=2)
        assert len(rows) == 2

    def test_head_in_memory(self):
        cat = Catalog(NORTHWIND)
        cat.register("small", pd.DataFrame({"x": [10, 20, 30]}))
        rows = cat.head("small", n=2)
        assert len(rows) == 2
        assert rows[0]["x"] == 10


class TestMemoryEstimate:
    """META-5: Detailed memory estimate tests."""

    def test_numeric_columns(self):
        cat = Catalog(NORTHWIND)
        cat.register("nums", pd.DataFrame({
            "i": pd.array([1, 2, 3], dtype="int64"),
            "f": pd.array([1.0, 2.0, 3.0], dtype="float32"),
        }))
        desc = cat.describe("nums")
        # int64 = 8 bytes, float32 = 4 bytes → 3 rows × (8 + 4) = 36
        assert desc["estimated_memory_bytes"] == 36

    def test_string_columns(self):
        cat = Catalog(NORTHWIND)
        cat.register("strs", pd.DataFrame({"s": ["hello", "world"]}))
        desc = cat.describe("strs")
        # object = 50 bytes estimate → 2 × 50 = 100, but can be 16 in newer pandas
        assert desc["estimated_memory_bytes"] in (16, 100)
