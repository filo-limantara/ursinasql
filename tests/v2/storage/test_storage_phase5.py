"""
Verification tests for Phase 5: Integration & Verification.

This test verifies:
    Task 5.1: URSINA-TORCH Integration
        - UrsinasDataset connects to BaseStorageEngine
        - pp.DataFrame (BaseDF) can be initialized from a URI
        - FileStorageEngine is the default save()/load() handler
        - BaseDF.save() / BaseDF.load() roundtrip

    Task 5.2: E2E Regression Tests
        - Top-1 routing recall on synthetic sharded data
        - Network outage resilience for VfsStorageEngine
"""

import pytest
import os
import sys
import json
import math
from unittest.mock import patch, MagicMock
from urllib.error import URLError

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..')))

from ursinas_core import (
    FileStorageEngine,
    VfsStorageEngine,
    BaseDF,
    EngineRegistry,
    UrsinasDataset,
    LookaheadBuffer,
    sync_read_partitions,
    CentroidRouter,
    CentroidInfo,
    GlobalDictionaryRegistry,
    ManifestV2,
    PartitionInfo,
    ColumnType,
    TableMetadata,
    ColumnSchema,
)
from ursinas_core.context import CTX
from ursinas_core.ir import IRNode
from ursinas_core.vfs_engine import _http_get_full


# ═════════════════════════════════════════════════════════════════════════
# Fixtures
# ═════════════════════════════════════════════════════════════════════════

@pytest.fixture
def urs_dir(tmp_path):
    """Create a multi-partition .urs directory for integration testing."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "integration_data"
    path.mkdir()

    # 5 partitions × 20 rows = 100 total rows
    total_rows = 0
    partitions = []
    for i in range(5):
        data = {
            "id": list(range(i * 20, (i + 1) * 20)),
            "feature_x": [float(j * 0.1 + i) for j in range(20)],
            "feature_y": [float(j * 0.5 - i) for j in range(20)],
        }
        table = pa.Table.from_pydict(data)
        pq.write_table(table, path / f"part_{i}.parquet")
        partitions.append({"id": i, "row_count": 20})
        total_rows += 20

    manifest = {
        "schema_version": "2.0",
        "meta": {"row_count": total_rows, "partition_count": 5},
        "columns": [
            {"name": "id", "dtype": "int64"},
            {"name": "feature_x", "dtype": "float64"},
            {"name": "feature_y", "dtype": "float64"},
        ],
        "partitions": partitions,
        "dictionaries": {},
        "routing": [],
        "indexes": [],
    }
    with open(path / "manifest.json", "w") as f:
        json.dump(manifest, f)

    return str(path)


@pytest.fixture
def urs_zip(tmp_path, urs_dir):
    """Create a .urs ZIP from the directory fixture."""
    import zipfile
    import shutil

    zip_path = tmp_path / "integration_data.urs"
    with zipfile.ZipFile(str(zip_path), 'w', zipfile.ZIP_STORED) as z:
        src = urs_dir
        for fname in os.listdir(src):
            z.write(os.path.join(src, fname), fname)

    return str(zip_path)


@pytest.fixture
def sharded_urs(tmp_path):
    """Create 4 sharded partitions with known centroids for routing tests."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "sharded_data"
    path.mkdir()

    # 4 clusters centered at known locations
    centroids = [
        [0.0, 0.0],    # shard 0: origin cluster
        [10.0, 0.0],   # shard 1: right cluster
        [0.0, 10.0],   # shard 2: top cluster
        [10.0, 10.0],  # shard 3: top-right cluster
    ]

    partitions = []
    total_rows = 0
    for shard_id, center in enumerate(centroids):
        # Generate 25 points near each centroid
        import random
        random.seed(42 + shard_id)
        xs = [center[0] + random.uniform(-0.5, 0.5) for _ in range(25)]
        ys = [center[1] + random.uniform(-0.5, 0.5) for _ in range(25)]

        data = {"x": xs, "y": ys}
        table = pa.Table.from_pydict(data)
        pq.write_table(table, path / f"part_{shard_id}.parquet")
        partitions.append({"id": shard_id, "row_count": 25})
        total_rows += 25

    # Build routing centroids
    router = CentroidRouter(namespace="xy_idx")
    for shard_id, center in enumerate(centroids):
        router.add_centroid(CentroidInfo(
            shard_id=shard_id,
            vector=center,
            radius=1.0,  # points are within ±0.5, so radius=1.0 is generous
            row_count=25,
        ))

    manifest = ManifestV2()
    manifest.set_table_meta(row_count=total_rows, partition_count=4)
    manifest.add_column("x", "float64")
    manifest.add_column("y", "float64")
    for p in partitions:
        manifest.add_partition(p["id"], row_count=p["row_count"], row_group_idx=0)
    manifest.add_routing(router)

    with open(path / "manifest.json", "w") as f:
        json.dump(manifest.to_dict(), f, indent=2)

    return str(path), centroids


# ═════════════════════════════════════════════════════════════════════════
# Task 5.1: UrsinasDataset Integration
# ═════════════════════════════════════════════════════════════════════════

class TestUrsinasDataset:
    """Verify UrsinasDataset connects to BaseStorageEngine."""

    def test_iterate_all_partitions(self, urs_dir):
        engine = FileStorageEngine(root_dir=os.path.dirname(urs_dir))
        ds = UrsinasDataset(engine, f"file://{urs_dir}")

        all_ids = []
        for batch in ds:
            all_ids.extend(batch["id"])

        assert len(all_ids) == 100
        assert all_ids == list(range(100))

    def test_column_projection(self, urs_dir):
        engine = FileStorageEngine(root_dir=os.path.dirname(urs_dir))
        ds = UrsinasDataset(engine, f"file://{urs_dir}", columns=["id", "feature_x"])

        for batch in ds:
            assert "id" in batch
            assert "feature_x" in batch
            assert "feature_y" not in batch

    def test_partition_count(self, urs_dir):
        engine = FileStorageEngine(root_dir=os.path.dirname(urs_dir))
        ds = UrsinasDataset(engine, f"file://{urs_dir}")
        assert ds.partition_count == 5

    def test_metadata_access(self, urs_dir):
        engine = FileStorageEngine(root_dir=os.path.dirname(urs_dir))
        ds = UrsinasDataset(engine, f"file://{urs_dir}")
        meta = ds.metadata
        assert meta.row_count == 100

    def test_row_mode_iteration(self, urs_dir):
        engine = FileStorageEngine(root_dir=os.path.dirname(urs_dir))
        ds = UrsinasDataset(engine, f"file://{urs_dir}", batch_mode=False)

        rows = list(ds)
        assert len(rows) == 100
        assert rows[0]["id"] == 0
        assert rows[99]["id"] == 99

    def test_zip_archive(self, urs_zip):
        engine = FileStorageEngine(root_dir=os.path.dirname(urs_zip))
        ds = UrsinasDataset(engine, f"file://{urs_zip}")

        total_rows = sum(len(batch["id"]) for batch in ds)
        assert total_rows == 100


# ═════════════════════════════════════════════════════════════════════════
# Task 5.1: BaseDF.from_uri and save/load
# ═════════════════════════════════════════════════════════════════════════

class TestBaseDFFromUri:
    """Verify pp.DataFrame can be initialized from a URI."""

    def test_from_uri_creates_df(self, urs_dir):
        ctx = CTX(name="test")
        df = BaseDF.from_uri(f"file://{urs_dir}", ctx=ctx)

        assert df.cols == ["id", "feature_x", "feature_y"]
        assert df.role == "data"
        assert df.prev_ops.op_type == "source"
        assert df.prev_ops.params["uri"] == f"file://{urs_dir}"

    def test_from_uri_schema_resolution(self, urs_dir):
        ctx = CTX(name="test")
        df = BaseDF.from_uri(f"file://{urs_dir}", ctx=ctx)

        schema = df.resolve_schema()
        assert schema.columns == ["id", "feature_x", "feature_y"]

    def test_from_uri_graph_parity(self, urs_dir):
        """The loaded DF should be registered in the CTX graph."""
        ctx = CTX(name="test")
        df = BaseDF.from_uri(f"file://{urs_dir}", ctx=ctx)

        assert df.id in ctx.hash_table
        assert df.id in ctx.ops_log
        assert ctx.ops_log[df.id].op_type == "source"

    def test_from_uri_with_zip(self, urs_zip):
        ctx = CTX(name="test")
        df = BaseDF.from_uri(f"file://{urs_zip}", ctx=ctx)
        assert "id" in df.cols

    def test_load_convenience(self, urs_dir):
        """BaseDF.load() should auto-create a CTX."""
        df = BaseDF.load(f"file://{urs_dir}")
        assert df.cols == ["id", "feature_x", "feature_y"]
        assert df.ctx is not None

    def test_save_roundtrip(self, urs_dir, tmp_path):
        """save() -> load() roundtrip should preserve schema."""
        # Load from source
        df = BaseDF.load(f"file://{urs_dir}")

        # Attach materialized data for save
        df._materialized_data = {
            "id": list(range(10)),
            "feature_x": [float(i) for i in range(10)],
            "feature_y": [float(i * 2) for i in range(10)],
        }

        # Save to new location
        out_path = tmp_path / "roundtrip_output"
        df.save(f"file://{out_path}")

        # Load back
        df2 = BaseDF.load(f"file://{out_path}")
        assert df2.cols == ["id", "feature_x", "feature_y"]

        # Verify data
        engine = FileStorageEngine(root_dir=os.path.dirname(out_path))
        data = engine.read_partition(f"file://{out_path}", 0)
        assert data["id"] == list(range(10))
        assert data["feature_x"] == [float(i) for i in range(10)]


class TestFileEngineDefault:
    """Verify FileStorageEngine is the default handler."""

    def test_default_registry_uses_file_engine(self, urs_dir):
        """from_uri without a registry should auto-create FileStorageEngine."""
        ctx = CTX(name="test")
        # This should work because from_uri creates a FileStorageEngine fallback
        df = BaseDF.from_uri(f"file://{urs_dir}", ctx=ctx)
        assert df.db_name == "file"

    def test_explicit_registry(self, urs_dir):
        """Test with an explicitly provided registry."""
        registry = EngineRegistry()
        engine = FileStorageEngine(root_dir=os.path.dirname(urs_dir))
        registry.register("file", engine)

        ctx = CTX(name="test")
        df = BaseDF.from_uri(f"file://{urs_dir}", ctx=ctx, registry=registry)
        assert df.cols == ["id", "feature_x", "feature_y"]


# ═════════════════════════════════════════════════════════════════════════
# Task 5.2: Top-1 Routing Recall
# ═════════════════════════════════════════════════════════════════════════

class TestTop1RoutingRecall:
    """Verify centroid routing correctly identifies shards."""

    def test_route_to_correct_shard(self, sharded_urs):
        """Query vectors near each centroid should route to the correct shard."""
        path, centroids = sharded_urs

        # Rebuild router from manifest
        engine = FileStorageEngine(root_dir=os.path.dirname(path))
        meta_data = json.loads(open(os.path.join(path, "manifest.json")).read())
        manifest = ManifestV2.load_from_dict(meta_data)
        router = manifest.get_router("xy_idx")

        assert router is not None
        assert router.n_shards == 4

        # Test: query near each centroid should route to that shard
        for expected_shard, center in enumerate(centroids):
            # Query slightly offset from centroid
            query = [center[0] + 0.1, center[1] - 0.1]
            shard_id = router.route(query)
            assert shard_id == expected_shard, \
                f"Query {query} near centroid {center} routed to shard {shard_id}, expected {expected_shard}"

    def test_routing_provability(self, sharded_urs):
        """Well-separated clusters should be provably routable."""
        path, centroids = sharded_urs

        meta_data = json.loads(open(os.path.join(path, "manifest.json")).read())
        manifest = ManifestV2.load_from_dict(meta_data)
        router = manifest.get_router("xy_idx")

        # Query at origin centroid (0,0) — well separated from others
        is_provable, best_id = router.is_provable([0.0, 0.0])
        assert best_id == 0
        assert is_provable is True

    def test_100_percent_recall_on_cluster_centers(self, sharded_urs):
        """All cluster center queries should achieve 100% routing recall."""
        path, centroids = sharded_urs

        meta_data = json.loads(open(os.path.join(path, "manifest.json")).read())
        manifest = ManifestV2.load_from_dict(meta_data)
        router = manifest.get_router("xy_idx")

        correct = 0
        total = len(centroids)
        for i, center in enumerate(centroids):
            if router.route(center) == i:
                correct += 1

        recall = correct / total
        assert recall == 1.0, f"Routing recall is {recall:.2%}, expected 100%"

    def test_recall_on_perturbed_queries(self, sharded_urs):
        """Points within cluster radius should route correctly."""
        path, centroids = sharded_urs
        import random
        random.seed(123)

        meta_data = json.loads(open(os.path.join(path, "manifest.json")).read())
        manifest = ManifestV2.load_from_dict(meta_data)
        router = manifest.get_router("xy_idx")

        correct = 0
        total = 0
        for expected_shard, center in enumerate(centroids):
            for _ in range(50):
                # Random point within ±0.3 of centroid (well within radius=1.0)
                query = [center[0] + random.uniform(-0.3, 0.3),
                         center[1] + random.uniform(-0.3, 0.3)]
                if router.route(query) == expected_shard:
                    correct += 1
                total += 1

        recall = correct / total
        assert recall == 1.0, f"Routing recall is {recall:.2%}, expected 100%"

    def test_data_integrity_after_routing(self, sharded_urs):
        """Data read from the routed shard should belong to that cluster."""
        path, centroids = sharded_urs

        engine = FileStorageEngine(root_dir=os.path.dirname(path))
        uri = f"file://{path}"

        meta_data = json.loads(open(os.path.join(path, "manifest.json")).read())
        manifest = ManifestV2.load_from_dict(meta_data)
        router = manifest.get_router("xy_idx")

        # Route to shard 2 (centered at [0, 10])
        query = [0.1, 9.9]
        shard_id = router.route(query)
        assert shard_id == 2

        # Read data from that shard
        data = engine.read_partition(uri, shard_id)
        # All y values should be near 10.0
        for y_val in data["y"]:
            assert abs(y_val - 10.0) < 1.0, f"y={y_val} is too far from centroid [0,10]"


# ═════════════════════════════════════════════════════════════════════════
# Task 5.2: Network Outage Resilience
# ═════════════════════════════════════════════════════════════════════════

class TestNetworkOutageResilience:
    """Verify VfsStorageEngine handles network failures gracefully."""

    def test_connection_error_after_retries(self):
        """After max retries, should raise ConnectionError."""
        engine = VfsStorageEngine(timeout=1, max_retries=2)

        with patch('ursinas_core.vfs_engine.urlopen', side_effect=URLError("Connection refused")):
            with pytest.raises(ConnectionError, match="Failed to fetch"):
                engine.get_metadata("https://example.com/data")

    def test_http_500_retries(self):
        """500 errors should be retried, then fail with ConnectionError."""
        from urllib.error import HTTPError

        mock_resp = MagicMock()
        mock_resp.status = 500
        mock_resp.code = 500
        error = HTTPError("https://example.com", 500, "Server Error", {}, None)

        engine = VfsStorageEngine(timeout=1, max_retries=1)

        with patch('ursinas_core.vfs_engine.urlopen', side_effect=error):
            with pytest.raises(ConnectionError, match="Failed to fetch"):
                engine.get_metadata("https://example.com/data")

    def test_http_404_no_retry(self):
        """404 errors should NOT be retried (non-retryable)."""
        from urllib.error import HTTPError

        error = HTTPError("https://example.com", 404, "Not Found", {}, None)
        engine = VfsStorageEngine(timeout=1, max_retries=3)

        with patch('ursinas_core.vfs_engine.urlopen', side_effect=error):
            with pytest.raises(HTTPError) as exc_info:
                engine.get_metadata("https://example.com/data")
            assert exc_info.value.code == 404

    def test_timeout_resilience(self):
        """Timeouts should be retried."""
        engine = VfsStorageEngine(timeout=1, max_retries=1)

        with patch('ursinas_core.vfs_engine.urlopen', side_effect=TimeoutError("timed out")):
            with pytest.raises(ConnectionError, match="Failed to fetch"):
                engine.get_metadata("https://example.com/data")

    def test_write_blocked_on_vfs(self):
        """VFS is read-only, writes should always fail."""
        engine = VfsStorageEngine()
        with pytest.raises(PermissionError, match="read-only"):
            engine.write_table("https://example.com/data", {"col": [1]})

    def test_metadata_cache_survives_partial_outage(self):
        """If metadata was cached before outage, it should still be available."""
        engine = VfsStorageEngine()

        # Manually seed the cache
        fake_meta = TableMetadata(
            columns=[ColumnSchema(name="x", dtype=ColumnType("float32"))],
            row_count=10,
        )
        engine._metadata_cache["https://example.com/data"] = fake_meta

        # Even with network down, cached metadata is returned
        result = engine.get_metadata("https://example.com/data")
        assert result.row_count == 10

    def test_close_clears_cache_forces_refetch(self):
        """After close(), cached metadata is gone and next access requires network."""
        engine = VfsStorageEngine()
        engine._metadata_cache["test"] = "cached"
        engine.close()

        assert len(engine._metadata_cache) == 0


# ═════════════════════════════════════════════════════════════════════════
# Integration: End-to-End Pipeline
# ═════════════════════════════════════════════════════════════════════════

class TestE2EPipeline:
    """Full pipeline: load -> route -> read -> verify."""

    def test_full_pipeline_with_routing(self, sharded_urs):
        """Load manifest, route query, read correct partition, verify data."""
        path, centroids = sharded_urs
        engine = FileStorageEngine(root_dir=os.path.dirname(path))
        uri = f"file://{path}"

        # Step 1: Load manifest
        meta = engine.get_metadata(uri)
        assert meta.row_count == 100

        # Step 2: Route a query
        meta_raw = json.loads(open(os.path.join(path, "manifest.json")).read())
        manifest = ManifestV2.load_from_dict(meta_raw)
        router = manifest.get_router("xy_idx")

        query = [9.8, 10.2]  # Near centroid [10, 10] -> shard 3
        shard_id = router.route(query)
        assert shard_id == 3

        # Step 3: Read partition
        data = engine.read_partition(uri, shard_id)
        assert len(data["x"]) == 25

        # Step 4: Verify data belongs to cluster 3
        for x, y in zip(data["x"], data["y"]):
            assert abs(x - 10.0) < 1.0
            assert abs(y - 10.0) < 1.0

    def test_parallel_partition_read(self, urs_dir):
        """sync_read_partitions reads all 5 partitions correctly."""
        engine = FileStorageEngine(root_dir=os.path.dirname(urs_dir))
        uri = f"file://{urs_dir}"

        results = sync_read_partitions(engine, uri, [0, 1, 2, 3, 4])
        assert len(results) == 5

        all_ids = []
        for r in results:
            all_ids.extend(r["id"])
        assert sorted(all_ids) == list(range(100))

    def test_dataset_with_lookahead(self, urs_dir):
        """UrsinasDataset with prefetching reads all data."""
        engine = FileStorageEngine(root_dir=os.path.dirname(urs_dir))
        ds = UrsinasDataset(engine, f"file://{urs_dir}", prefetch_count=3)

        total = sum(len(b["id"]) for b in ds)
        assert total == 100


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
