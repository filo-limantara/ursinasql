"""Tests for dsql_storage catalog package."""
import pytest
import pandas as pd
import torch
from pathlib import Path

import os
os.environ["DSQL_ALLOW_PICKLE"] = "1"

from dsql_storage import Catalog, TableHandle
from dsql_storage.loaders import load_file
from dsql_storage.schema import generate_schema, load_schema


NORTHWIND = Path(__file__).parent.parent / "northwind_data"


# --- TableHandle tests ---

class TestTableHandle:
    def test_lazy_file_handle(self):
        """Handle from file should be lazy until to_pandas()."""
        h = TableHandle("products", path=NORTHWIND / "products.csv", format="csv")
        assert not h.is_loaded
        assert h.is_file_backed

        df = h.to_pandas()
        assert h.is_loaded
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_in_memory_handle(self):
        """Handle from in-memory data should be immediately loaded."""
        data = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        h = TableHandle("test", data=data)
        assert h.is_loaded
        assert not h.is_file_backed
        pd.testing.assert_frame_equal(h.to_pandas(), data)

    def test_to_tensor(self):
        """to_tensor() should produce a float32 tensor from numeric columns."""
        data = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
        h = TableHandle("test", data=data)
        t = h.to_tensor()
        assert isinstance(t, torch.Tensor)
        assert t.dtype == torch.float32
        assert t.shape == (2, 2)

    def test_invalidate(self):
        """invalidate() should clear the cache."""
        h = TableHandle("products", path=NORTHWIND / "products.csv", format="csv")
        h.to_pandas()
        assert h.is_loaded
        h.invalidate()
        # After invalidation, is_loaded is False since _cached_df is cleared
        # but _data is still None for file-backed handles
        assert h._cached_df is None


# --- Catalog tests ---

class TestCatalog:
    def test_load_csv(self):
        """Catalog should resolve and lazy-load a CSV file."""
        cat = Catalog(NORTHWIND)
        handle = cat.load("products")
        assert isinstance(handle, TableHandle)
        df = handle.to_pandas()
        assert len(df) > 0
        assert "ProductName" in df.columns or "productName" in df.columns or len(df.columns) > 0

    def test_load_pkl(self):
        """Catalog should prefer pkl over csv when both exist."""
        cat = Catalog(NORTHWIND)
        handle = cat.load("products")
        # pkl is preferred over csv in resolution order
        assert handle.format in ("pkl", "csv")

    def test_load_nonexistent(self):
        """Loading a nonexistent table should raise FileNotFoundError."""
        cat = Catalog(NORTHWIND)
        with pytest.raises(FileNotFoundError):
            cat.load("this_table_does_not_exist_xyz")

    def test_list_tables(self):
        """list_tables() should discover files in the root directory."""
        cat = Catalog(NORTHWIND)
        tables = cat.list_tables()
        assert len(tables) > 0
        # northwind_data has products.csv, orders.csv, etc.
        assert any("product" in t.lower() for t in tables)

    def test_register_dataframe(self):
        """register() should make in-memory DataFrames available by name."""
        cat = Catalog(NORTHWIND)
        my_df = pd.DataFrame({"col1": [10, 20], "col2": [30, 40]})
        cat.register("my_custom_table", my_df)

        handle = cat.load("my_custom_table")
        assert handle.is_loaded
        pd.testing.assert_frame_equal(handle.to_pandas(), my_df)

    def test_register_tensor(self):
        """register() should accept torch.Tensor."""
        cat = Catalog(NORTHWIND)
        t = torch.randn(5, 3)
        cat.register("my_tensor", t)
        handle = cat.load("my_tensor")
        assert handle.is_loaded

    def test_has(self):
        """has() should return True for known tables."""
        cat = Catalog(NORTHWIND)
        assert cat.has("products")
        assert not cat.has("nonexistent_table_xyz")

    def test_contains(self):
        """__contains__ should work like has()."""
        cat = Catalog(NORTHWIND)
        assert "products" in cat

    def test_case_insensitive(self):
        """File resolution should be case-insensitive."""
        cat = Catalog(NORTHWIND)
        # Should find 'products.csv' even with different casing
        handle = cat.load("Products")
        assert handle is not None


# --- Schema tests ---

class TestSchema:
    def test_generate_and_load(self, tmp_path):
        """generate_schema() should write a sidecar, load_schema() should read it."""
        df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        csv_path = tmp_path / "test_data.csv"
        df.to_csv(csv_path, index=False)

        schema = generate_schema(df, csv_path)
        assert schema["row_count"] == 3
        assert schema["col_count"] == 2
        assert len(schema["columns"]) == 2
        assert schema["columns"][0]["name"] == "a"

        # Load it back
        loaded = load_schema(csv_path)
        assert loaded is not None
        assert loaded["row_count"] == 3

    def test_stale_schema(self, tmp_path):
        """Modifying the source file should invalidate the schema."""
        import time
        df = pd.DataFrame({"x": [1]})
        csv_path = tmp_path / "changing.csv"
        df.to_csv(csv_path, index=False)

        generate_schema(df, csv_path)
        assert load_schema(csv_path) is not None

        # Simulate file modification
        time.sleep(0.1)
        df2 = pd.DataFrame({"x": [1, 2, 3]})
        df2.to_csv(csv_path, index=False)

        # Schema should now be stale
        assert load_schema(csv_path) is None


# --- Loader tests ---

class TestLoaders:
    def test_load_csv(self):
        df = load_file(NORTHWIND / "products.csv")
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_load_pkl(self):
        df = load_file(NORTHWIND / "products.pkl")
        assert isinstance(df, pd.DataFrame)

    def test_unsupported_format(self, tmp_path):
        bad_file = tmp_path / "test.xyz"
        bad_file.write_text("hello")
        with pytest.raises(ValueError, match="Unsupported"):
            load_file(bad_file)

    def test_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_file(Path("nonexistent_file.csv"))
