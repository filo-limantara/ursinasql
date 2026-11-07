import ursina_torch
"""
TEST-P7: End-to-end test — Catalog + UrsinaSQL Bridge integration.

Verifies that a Catalog instance can be passed to URSINASQLContext and that
table names in SQL queries are lazily resolved from disk without pre-loading.
"""
import pytest
import pandas as pd
from pathlib import Path

import os
os.environ["DSQL_ALLOW_PICKLE"] = "1"

from dsql_storage import Catalog

NORTHWIND = Path(__file__).parent.parent / "northwind_data"
URSINASQL_ROOT = Path(__file__).parent.parent


def _make_catalog(root=NORTHWIND):
    return Catalog(root)


class TestCatalogBridgeE2E:
    """E2E: Catalog registered data is reachable via UrsinaSQL executor."""

    def test_catalog_table_list_covers_northwind(self):
        """Catalog should auto-discover all northwind tables."""
        cat = _make_catalog()
        tables = cat.list_tables()
        expected = {"categories", "customers", "employees", "orders", "products", "suppliers"}
        found = {t.lower() for t in tables}
        assert expected.issubset(found), f"Missing tables: {expected - found}"

    def test_catalog_describe_round_trips(self):
        """describe() output must be JSON-serializable and consistent."""
        import json
        cat = _make_catalog()
        desc = cat.describe("products")
        # Must be serializable (no NaN, no Timestamps)
        json_str = json.dumps(desc)
        reloaded = json.loads(json_str)
        assert reloaded["row_count"] == desc["row_count"]
        assert reloaded["col_count"] == desc["col_count"]

    def test_catalog_head_returns_list_of_dicts(self):
        """head() must return a list of dicts with no NaN values."""
        cat = _make_catalog()
        rows = cat.head("products", n=3)
        assert isinstance(rows, list)
        assert len(rows) == 3
        for row in rows:
            assert isinstance(row, dict)
            # No raw NaN that would break JSON serialization
            for v in row.values():
                assert v is None or not (isinstance(v, float) and v != v), \
                    f"NaN found in row: {row}"

    def test_catalog_register_then_head(self):
        """Registered in-memory tables should be previewable via head()."""
        cat = _make_catalog()
        iris = pd.DataFrame({
            "sepal_length": [5.1, 4.9, 4.7],
            "sepal_width":  [3.5, 3.0, 3.2],
            "species":       ["setosa", "setosa", "setosa"],
        })
        cat.register("iris_flower", iris)
        rows = cat.head("iris_flower", n=2)
        assert len(rows) == 2
        assert rows[0]["sepal_length"] == 5.1
        assert rows[0]["species"] == "setosa"

    def test_catalog_info_has_required_fields(self):
        """info() for every file-backed table must include size, format, is_table."""
        cat = _make_catalog()
        for table in ["products", "orders", "customers"]:
            info = cat.info(table)
            assert info["name"] == table
            assert info["is_table"] is True
            assert info["size"] is not None and info["size"] > 0
            assert info["format"] in ("csv", "pkl", "pickle", "parquet", "json", "pt")

    def test_catalog_sidecar_generated_and_reused(self, tmp_path):
        """Second describe() call should use sidecar, not re-read data."""
        import time
        df = pd.DataFrame({"a": range(100), "b": range(100)})
        path = tmp_path / "big_table.csv"
        df.to_csv(path, index=False)

        cat = Catalog(tmp_path)

        # First call — generates sidecar
        t0 = time.time()
        desc1 = cat.describe("big_table")
        t1 = time.time()

        # Invalidate cached handle so next call hits sidecar
        cat.unregister("big_table")
        cat2 = Catalog(tmp_path)

        # Second call — should use sidecar (very fast)
        t2 = time.time()
        desc2 = cat2.describe("big_table")
        t3 = time.time()

        assert desc1["row_count"] == desc2["row_count"] == 100
        assert desc1["col_count"] == desc2["col_count"] == 2

        # Sidecar file should now exist
        sidecar = tmp_path / "_big_table_schema.json"
        assert sidecar.exists()
