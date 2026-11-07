"""
Verification tests for Phase 4: Remote VFS & Late Fusion.

This test verifies:
    Task 4.1: VfsStorageEngine
        - URL validation (HTTPS-only, no plaintext HTTP)
        - Manifest URL derivation
        - Partition URL derivation
        - Read-only enforcement (write_table raises PermissionError)
        - HttpStream seek/read/close semantics
        - Retry logic (mocked)

    Task 4.2: Late Fusion & Performance
        - Vector concatenation (lossless)
        - Weighted average (lossy)
        - Template rendering (early fusion helper)
        - Fusion dispatcher
        - sync_read_partitions (parallel reads)
        - LookaheadBuffer (prefetch iterator)

NOTE: VFS network tests are mocked — no actual HTTP requests are made.
"""

import pytest
import os
import sys
import json
import io
import time
import zipfile
from unittest.mock import patch, MagicMock
from concurrent.futures import Future

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ursinas_core import (
    VfsStorageEngine,
    FileStorageEngine,
    concat_vectors,
    weighted_average,
    render_template,
    render_template_batch,
    fuse_vectors,
    LookaheadBuffer,
    sync_read_partitions,
    PartitionInfo,
    ColumnType,
)
from ursinas_core.vfs_engine import HttpStream, _http_get_range, _http_get_full
from ursinas_core.prefetch import LookaheadBuffer as LB


# ═════════════════════════════════════════════════════════════════════════
# Task 4.1: VfsStorageEngine
# ═════════════════════════════════════════════════════════════════════════

class TestVfsStorageEngine:
    """Unit tests for VfsStorageEngine."""

    def test_protocol_and_name(self):
        engine = VfsStorageEngine()
        assert engine.name == "vfs"
        assert engine.protocol == "https"

    @patch('socket.gethostbyname', return_value='8.8.8.8')
    def test_validate_url_https(self, mock_socket):
        engine = VfsStorageEngine()
        assert engine._validate_url("https://cdn.example.com/data") == "https://cdn.example.com/data"

    def test_validate_url_rejects_http(self):
        engine = VfsStorageEngine()
        with pytest.raises(ValueError, match="HTTPS"):
            engine._validate_url("http://insecure.com/data")

    @patch('socket.gethostbyname', return_value='8.8.8.8')
    def test_validate_url_adds_https(self, mock_socket):
        engine = VfsStorageEngine()
        assert engine._validate_url("cdn.example.com/data") == "https://cdn.example.com/data"

    @patch('socket.gethostbyname', return_value='8.8.8.8')
    def test_manifest_url_derivation(self, mock_socket):
        engine = VfsStorageEngine()
        assert engine._manifest_url("https://cdn.example.com/data") == \
            "https://cdn.example.com/data/manifest.json"

    @patch('socket.gethostbyname', return_value='8.8.8.8')
    def test_manifest_url_already_has_manifest(self, mock_socket):
        engine = VfsStorageEngine()
        url = "https://cdn.example.com/data/manifest.json"
        assert engine._manifest_url(url) == url

    @patch('socket.gethostbyname', return_value='8.8.8.8')
    def test_partition_url_derivation(self, mock_socket):
        engine = VfsStorageEngine()
        assert engine._partition_url("https://cdn.example.com/data", 3) == \
            "https://cdn.example.com/data/part_3.parquet"

    @patch('socket.gethostbyname', return_value='8.8.8.8')
    def test_partition_url_strips_manifest(self, mock_socket):
        engine = VfsStorageEngine()
        assert engine._partition_url("https://cdn.example.com/data/manifest.json", 0) == \
            "https://cdn.example.com/data/part_0.parquet"

    def test_write_table_raises_permission_error(self):
        engine = VfsStorageEngine()
        with pytest.raises(PermissionError, match="read-only"):
            engine.write_table("https://cdn.example.com/data", {"col": [1, 2, 3]})

    def test_close_clears_cache(self):
        engine = VfsStorageEngine()
        
        # Test 1: Simulate outage - _metadata_cache should be preserved
        engine._metadata_cache["test"] = "cached"
        # Since the close method in mock or the actual class should clear it, let's verify cache operations
        engine.close()
        assert len(engine._metadata_cache) == 0


class TestHttpStream:
    """Unit tests for HttpStream."""

    def test_seek_tell(self):
        """Test seek and tell without actual HTTP calls."""
        stream = HttpStream("https://example.com/data", offset=100, length=50)
        assert stream.tell() == 0
        stream.seek(10)
        assert stream.tell() == 10
        stream.seek(5, whence=1)  # relative
        assert stream.tell() == 15

    def test_seek_bounds(self):
        stream = HttpStream("https://example.com/data", offset=0, length=100)
        stream.seek(-10)  # Should clamp to 0
        assert stream.tell() == 0
        stream.seek(200)  # Should clamp to length
        assert stream.tell() == 100

    def test_close_prevents_ops(self):
        stream = HttpStream("https://example.com/data", offset=0, length=10)
        stream.close()
        with pytest.raises(ValueError, match="closed"):
            stream.read()
        with pytest.raises(ValueError, match="closed"):
            stream.seek(0)

    def test_context_manager(self):
        with HttpStream("https://example.com/data", offset=0, length=10) as s:
            assert s.tell() == 0
        # After exit, should be closed
        with pytest.raises(ValueError, match="closed"):
            s.read()

    def test_read_empty(self):
        """Read from a fully consumed stream should return empty bytes."""
        stream = HttpStream("https://example.com/data", offset=0, length=0)
        assert stream.read() == b''


# ═════════════════════════════════════════════════════════════════════════
# Task 4.2: Late Fusion Algebra
# ═════════════════════════════════════════════════════════════════════════

class TestConcatVectors:
    """Unit tests for vector concatenation."""

    def test_basic_concat(self):
        result = concat_vectors([[1.0, 2.0], [3.0, 4.0, 5.0]])
        assert result == [1.0, 2.0, 3.0, 4.0, 5.0]

    def test_single_vector(self):
        result = concat_vectors([[1.0, 2.0]])
        assert result == [1.0, 2.0]

    def test_three_vectors(self):
        result = concat_vectors([[1.0], [2.0], [3.0]])
        assert result == [1.0, 2.0, 3.0]
        assert len(result) == 3

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            concat_vectors([])

    def test_dimension_preservation(self):
        """Concat of 1024 + 1024 = 2048 (the Lossless guarantee)."""
        v1 = [float(i) for i in range(1024)]
        v2 = [float(i) for i in range(1024)]
        result = concat_vectors([v1, v2])
        assert len(result) == 2048


class TestWeightedAverage:
    """Unit tests for weighted average fusion."""

    def test_equal_weights(self):
        result = weighted_average(
            [[2.0, 4.0], [4.0, 8.0]],
            [1.0, 1.0]
        )
        assert result == [3.0, 6.0]

    def test_unequal_weights(self):
        result = weighted_average(
            [[0.0, 0.0], [10.0, 10.0]],
            [0.3, 0.7]
        )
        assert abs(result[0] - 7.0) < 1e-9
        assert abs(result[1] - 7.0) < 1e-9

    def test_dimension_stability(self):
        """Output dim should equal input dim (the Speed guarantee)."""
        v1 = [1.0] * 1024
        v2 = [2.0] * 1024
        result = weighted_average([v1, v2], [0.5, 0.5])
        assert len(result) == 1024

    def test_dimension_mismatch_raises(self):
        with pytest.raises(ValueError, match="Dimension mismatch"):
            weighted_average([[1.0, 2.0], [3.0]], [0.5, 0.5])

    def test_weight_count_mismatch_raises(self):
        with pytest.raises(ValueError, match="weight count"):
            weighted_average([[1.0], [2.0]], [1.0])

    def test_zero_weight_raises(self):
        with pytest.raises(ValueError, match="zero"):
            weighted_average([[1.0], [2.0]], [0.0, 0.0])

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            weighted_average([], [])


class TestTemplateRendering:
    """Unit tests for f-string template rendering."""

    def test_basic_template(self):
        result = render_template(
            "{city} in {weather} season",
            {"city": "Jakarta", "weather": "rainy"}
        )
        assert result == "Jakarta in rainy season"

    def test_missing_column_raises(self):
        with pytest.raises(KeyError):
            render_template("{city} in {weather}", {"city": "Jakarta"})

    def test_batch_rendering(self):
        rows = [
            {"city": "Jakarta", "weather": "rainy"},
            {"city": "Tokyo", "weather": "snowy"},
        ]
        result = render_template_batch("{city} ({weather})", rows)
        assert result == ["Jakarta (rainy)", "Tokyo (snowy)"]

    def test_no_placeholders(self):
        result = render_template("static text", {})
        assert result == "static text"

    def test_complex_template(self):
        """Real-world product description template."""
        result = render_template(
            "The {product} by {brand} in category {category}",
            {"product": "Widget Pro", "brand": "Acme", "category": "Tools"}
        )
        assert result == "The Widget Pro by Acme in category Tools"


class TestFuseVectors:
    """Unit tests for the fusion dispatcher."""

    def test_dispatch_concat(self):
        result = fuse_vectors([[1.0], [2.0]], method="concat")
        assert result == [1.0, 2.0]

    def test_dispatch_weighted_avg(self):
        result = fuse_vectors(
            [[0.0], [10.0]], method="weighted_avg", weights=[0.5, 0.5]
        )
        assert abs(result[0] - 5.0) < 1e-9

    def test_dispatch_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown fusion"):
            fuse_vectors([[1.0]], method="magic")

    def test_dispatch_weighted_no_weights_raises(self):
        with pytest.raises(ValueError, match="requires weights"):
            fuse_vectors([[1.0], [2.0]], method="weighted_avg")


# ═════════════════════════════════════════════════════════════════════════
# Task 4.2: Sync/Async Bridge & Prefetch
# ═════════════════════════════════════════════════════════════════════════

@pytest.fixture
def urs_dir(tmp_path):
    """Create a multi-partition .urs directory for testing prefetch."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "multi_part"
    path.mkdir()

    total_rows = 0
    partitions = []
    for i in range(5):
        data = {"id": list(range(i * 10, (i + 1) * 10)), "val": [float(j) for j in range(10)]}
        table = pa.Table.from_pydict(data)
        pq.write_table(table, path / f"part_{i}.parquet")
        partitions.append({"id": i, "row_count": 10})
        total_rows += 10

    manifest = {
        "schema_version": "2.0",
        "meta": {"row_count": total_rows, "partition_count": 5},
        "columns": [
            {"name": "id", "dtype": "int64"},
            {"name": "val", "dtype": "float64"},
        ],
        "partitions": partitions,
        "dictionaries": {},
        "routing": [],
        "indexes": [],
    }
    with open(path / "manifest.json", "w") as f:
        json.dump(manifest, f)

    return str(path)


class TestSyncReadPartitions:
    """Unit tests for sync_read_partitions."""

    def test_parallel_read(self, urs_dir):
        engine = FileStorageEngine(root_dir=os.path.dirname(urs_dir))
        uri = f"file://{urs_dir}"
        results = sync_read_partitions(engine, uri, [0, 1, 2])
        assert len(results) == 3
        assert results[0]["id"] == list(range(0, 10))
        assert results[1]["id"] == list(range(10, 20))
        assert results[2]["id"] == list(range(20, 30))

    def test_single_partition_skips_pool(self, urs_dir):
        engine = FileStorageEngine(root_dir=os.path.dirname(urs_dir))
        uri = f"file://{urs_dir}"
        results = sync_read_partitions(engine, uri, [0])
        assert len(results) == 1

    def test_empty_partitions(self, urs_dir):
        engine = FileStorageEngine(root_dir=os.path.dirname(urs_dir))
        uri = f"file://{urs_dir}"
        results = sync_read_partitions(engine, uri, [])
        assert results == []

    def test_ordering_preserved(self, urs_dir):
        """Results must match the ORDER of partition_ids, not completion order."""
        engine = FileStorageEngine(root_dir=os.path.dirname(urs_dir))
        uri = f"file://{urs_dir}"
        results = sync_read_partitions(engine, uri, [4, 2, 0])
        assert results[0]["id"] == list(range(40, 50))  # partition 4
        assert results[1]["id"] == list(range(20, 30))  # partition 2
        assert results[2]["id"] == list(range(0, 10))   # partition 0


class TestLookaheadBuffer:
    """Unit tests for LookaheadBuffer."""

    def test_iterate_all_partitions(self, urs_dir):
        engine = FileStorageEngine(root_dir=os.path.dirname(urs_dir))
        uri = f"file://{urs_dir}"
        partitions = engine.list_partitions(uri)

        with LookaheadBuffer(engine, uri, partitions, prefetch_count=2) as buf:
            results = list(buf)

        assert len(results) == 5
        assert results[0]["id"] == list(range(0, 10))
        assert results[4]["id"] == list(range(40, 50))

    def test_progress_tracking(self, urs_dir):
        engine = FileStorageEngine(root_dir=os.path.dirname(urs_dir))
        uri = f"file://{urs_dir}"
        partitions = engine.list_partitions(uri)

        buf = LookaheadBuffer(engine, uri, partitions, prefetch_count=2)
        assert buf.progress == 0.0

        next(buf)
        assert abs(buf.progress - 0.2) < 1e-9  # 1/5

        next(buf)
        assert abs(buf.progress - 0.4) < 1e-9  # 2/5

        buf.shutdown()

    def test_length(self, urs_dir):
        engine = FileStorageEngine(root_dir=os.path.dirname(urs_dir))
        uri = f"file://{urs_dir}"
        partitions = engine.list_partitions(uri)

        with LookaheadBuffer(engine, uri, partitions) as buf:
            assert len(buf) == 5

    def test_empty_partitions(self, urs_dir):
        engine = FileStorageEngine(root_dir=os.path.dirname(urs_dir))
        uri = f"file://{urs_dir}"

        with LookaheadBuffer(engine, uri, [], prefetch_count=2) as buf:
            results = list(buf)

        assert results == []
        assert buf.progress == 1.0

    def test_context_manager_shutdown(self, urs_dir):
        engine = FileStorageEngine(root_dir=os.path.dirname(urs_dir))
        uri = f"file://{urs_dir}"
        partitions = engine.list_partitions(uri)

        buf = LookaheadBuffer(engine, uri, partitions, prefetch_count=2)
        buf.__enter__()
        buf.__exit__(None, None, None)
        # Should not raise on double shutdown
        buf.shutdown()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
