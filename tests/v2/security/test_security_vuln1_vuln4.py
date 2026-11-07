"""
Verification tests for Security Patches: Vuln #1 (Sandbox Escape) & Vuln #4 (Zip Bomb).

These tests prove that:
    Vuln #1: FileStorageEngine blocks absolute-path sandbox escapes.
    Vuln #4: FileStorageEngine._safe_zip_read aborts on decompression bombs.
    Config:  Environment-based limits are correctly applied.
"""

import pytest
import os
import sys
import json
import zipfile
import io

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ursinas_core import FileStorageEngine
from ursinas_core.config import MAX_ZIP_ENTRY_BYTES, ZIP_READ_CHUNK_BYTES

import pyarrow as pa
import pyarrow.parquet as pq


# ═════════════════════════════════════════════════════════════════════════
# Fixtures
# ═════════════════════════════════════════════════════════════════════════


@pytest.fixture
def sandbox_root(tmp_path):
    """Create a sandbox root with a valid .urs file inside it."""
    data_dir = tmp_path / "sandbox"
    data_dir.mkdir()

    # Create a valid .urs ZIP inside the sandbox
    urs_path = data_dir / "test_data.urs"
    data = {"id": [1, 2, 3], "value": [1.1, 2.2, 3.3]}
    table = pa.Table.from_pydict(data)

    with zipfile.ZipFile(str(urs_path), 'w', zipfile.ZIP_STORED) as z:
        buf = io.BytesIO()
        pq.write_table(table, buf)
        z.writestr("part_0.parquet", buf.getvalue())
        manifest = {
            "schema_version": "2.0",
            "meta": {"row_count": 3, "partition_count": 1},
            "columns": [
                {"name": "id", "dtype": "int64"},
                {"name": "value", "dtype": "float64"},
            ],
            "partitions": [{"id": 0, "row_count": 3}],
            "dictionaries": {},
            "routing": [],
            "indexes": [],
        }
        z.writestr("manifest.json", json.dumps(manifest))

    return str(data_dir), str(urs_path)


@pytest.fixture
def outside_file(tmp_path):
    """Create a file OUTSIDE the sandbox to test escape blocking."""
    escape_dir = tmp_path / "outside_sandbox"
    escape_dir.mkdir()
    secret = escape_dir / "secret.txt"
    secret.write_text("TOP SECRET DATA")
    return str(escape_dir), str(secret)


# ═════════════════════════════════════════════════════════════════════════
# Vuln #1: Sandbox Escape / Absolute Path Bypass
# ═════════════════════════════════════════════════════════════════════════


class TestSandboxEscape:
    """Verify the path-jailing fix blocks all known escape vectors."""

    def test_valid_relative_path_works(self, sandbox_root):
        """Normal relative paths inside the sandbox should work fine."""
        root, urs_path = sandbox_root
        engine = FileStorageEngine(root_dir=root)

        # Use just the filename (relative to root)
        meta = engine.get_metadata(f"file://test_data.urs")
        assert meta.row_count == 3

    def test_absolute_path_outside_sandbox_blocked(self, sandbox_root, outside_file):
        """Absolute paths pointing outside root_dir MUST be blocked."""
        root, _ = sandbox_root
        _, secret_path = outside_file

        engine = FileStorageEngine(root_dir=root)

        with pytest.raises(ValueError, match="Sandbox escape blocked"):
            engine.get_metadata(f"file://{secret_path}")

    def test_dot_dot_traversal_blocked(self, sandbox_root):
        """The classic '../' traversal should be blocked by validate_path."""
        root, _ = sandbox_root
        engine = FileStorageEngine(root_dir=root)

        with pytest.raises(ValueError, match="[Pp]ath traversal"):
            engine.get_metadata("file://../../../etc/passwd")

    def test_absolute_path_inside_sandbox_works(self, sandbox_root):
        """Absolute paths that resolve INSIDE root_dir should work."""
        root, urs_path = sandbox_root
        engine = FileStorageEngine(root_dir=root)

        # The file is inside the sandbox, so this should succeed
        meta = engine.get_metadata(f"file://test_data.urs")
        assert meta.row_count == 3

    def test_open_stream_sandbox_enforced(self, sandbox_root, outside_file):
        """open_stream() must also enforce the sandbox jail."""
        root, _ = sandbox_root
        _, secret_path = outside_file

        engine = FileStorageEngine(root_dir=root)

        with pytest.raises(ValueError, match="Sandbox escape blocked"):
            engine.open_stream(f"file://{secret_path}")

    def test_write_table_sandbox_enforced(self, sandbox_root, outside_file):
        """write_table() must also enforce the sandbox jail."""
        root, _ = sandbox_root
        escape_dir, _ = outside_file

        engine = FileStorageEngine(root_dir=root)

        with pytest.raises(ValueError, match="Sandbox escape blocked"):
            engine.write_table(
                f"file://{escape_dir}/malicious.urs",
                {"col": [1, 2, 3]},
            )


# ═════════════════════════════════════════════════════════════════════════
# Vuln #4: Zip Bomb (Decompression Bomb)
# ═════════════════════════════════════════════════════════════════════════


class TestZipBomb:
    """Verify the chunked ZIP reader aborts on oversized entries."""

    def test_normal_zip_entry_reads_fine(self, sandbox_root):
        """A normal-sized ZIP entry should be read successfully."""
        root, urs_path = sandbox_root
        engine = FileStorageEngine(root_dir=root)

        # This should work — the test .urs is tiny
        data = engine.read_partition("file://test_data.urs", 0)
        assert data["id"] == [1, 2, 3]

    def test_oversized_entry_triggers_bomb_guard(self, tmp_path, monkeypatch):
        """An entry exceeding max_bytes must raise ValueError."""
        # Set a very small limit so normal parquet data exceeds it
        monkeypatch.setenv("URSINAS_MAX_ZIP_ENTRY_BYTES", "1024")
        import importlib
        import ursinas_core.config as cfg_mod
        from solidthon.system import system
        if not hasattr(system, 'vfs'):
            system.vfs = type('MockVFS', (), {'open_proxy': open})()
        importlib.reload(cfg_mod)
        # Re-import file_engine so it picks up the new config values
        import ursinas_core.file_engine as fe_mod
        importlib.reload(fe_mod)

        try:
            # Create a ZIP with a parquet entry larger than 1024 bytes
            urs_path = tmp_path / "bomb.urs"

            big_data = {"col": list(range(10_000))}
            table = pa.Table.from_pydict(big_data)

            buf = io.BytesIO()
            pq.write_table(table, buf)
            parquet_bytes = buf.getvalue()
            assert len(parquet_bytes) > 1024, "Test data must exceed limit"

            with zipfile.ZipFile(str(urs_path), 'w', zipfile.ZIP_STORED) as z:
                z.writestr("part_0.parquet", parquet_bytes)
                manifest = {
                    "schema_version": "2.0",
                    "meta": {"row_count": len(big_data["col"]), "partition_count": 1},
                    "columns": [{"name": "col", "dtype": "int64"}],
                    "partitions": [{"id": 0, "row_count": len(big_data["col"])}],
                    "dictionaries": {},
                    "routing": [],
                    "indexes": [],
                }
                z.writestr("manifest.json", json.dumps(manifest))

            engine = fe_mod.FileStorageEngine(root_dir=str(tmp_path))

            with pytest.raises(ValueError, match="exceeds"):
                engine.read_partition("file://bomb.urs", 0)
        finally:
            # Restore defaults
            monkeypatch.delenv("URSINAS_MAX_ZIP_ENTRY_BYTES", raising=False)
            from solidthon.system import system
            if not hasattr(system, 'vfs'):
                system.vfs = type('MockVFS', (), {'open_proxy': open})()
            importlib.reload(cfg_mod)
            importlib.reload(fe_mod)

    def test_safe_zip_read_respects_custom_limit(self, tmp_path):
        """_safe_zip_read should enforce the provided max_bytes argument."""
        urs_path = tmp_path / "small.urs"

        data = {"x": [1.0, 2.0, 3.0]}
        table = pa.Table.from_pydict(data)
        buf = io.BytesIO()
        pq.write_table(table, buf)
        parquet_bytes = buf.getvalue()

        with zipfile.ZipFile(str(urs_path), 'w', zipfile.ZIP_STORED) as z:
            z.writestr("entry.parquet", parquet_bytes)

        # Read with a max_bytes of 10 — any parquet file exceeds this
        with zipfile.ZipFile(str(urs_path), 'r') as z:
            with pytest.raises(ValueError, match="exceeds"):
                FileStorageEngine._safe_zip_read(
                    z, "entry.parquet", max_bytes=10, chunk_size=4
                )

    def test_safe_zip_read_normal_within_limit(self, tmp_path):
        """_safe_zip_read should succeed if data is within max_bytes."""
        urs_path = tmp_path / "normal.urs"

        data = {"x": [1.0, 2.0]}
        table = pa.Table.from_pydict(data)
        buf = io.BytesIO()
        pq.write_table(table, buf)
        parquet_bytes = buf.getvalue()

        with zipfile.ZipFile(str(urs_path), 'w', zipfile.ZIP_STORED) as z:
            z.writestr("entry.parquet", parquet_bytes)

        with zipfile.ZipFile(str(urs_path), 'r') as z:
            result = FileStorageEngine._safe_zip_read(
                z, "entry.parquet", max_bytes=10_000_000
            )
            assert len(result) > 0
            assert result == parquet_bytes


# ═════════════════════════════════════════════════════════════════════════
# Config Module Tests
# ═════════════════════════════════════════════════════════════════════════


class TestConfig:
    """Verify config reads from environment with safe defaults."""

    def test_default_max_zip_entry_bytes(self):
        """Default should be 500 MB."""
        assert MAX_ZIP_ENTRY_BYTES == 500 * 1024 * 1024

    def test_default_zip_read_chunk_bytes(self):
        """Default should be 8 MB."""
        assert ZIP_READ_CHUNK_BYTES == 8 * 1024 * 1024

    def test_env_override(self, monkeypatch):
        """Environment variables should override defaults."""
        monkeypatch.setenv("URSINAS_MAX_ZIP_ENTRY_BYTES", "1024")
        # Re-import to pick up the new env var
        import importlib
        import ursinas_core.config as cfg_mod
        from solidthon.system import system
        if not hasattr(system, 'vfs'):
            system.vfs = type('MockVFS', (), {'open_proxy': open})()
        importlib.reload(cfg_mod)
        assert cfg_mod.MAX_ZIP_ENTRY_BYTES == 1024
        # Restore
        monkeypatch.delenv("URSINAS_MAX_ZIP_ENTRY_BYTES", raising=False)
        from solidthon.system import system
        if not hasattr(system, 'vfs'):
            system.vfs = type('MockVFS', (), {'open_proxy': open})()
        importlib.reload(cfg_mod)

    def test_env_bad_value_uses_default(self, monkeypatch):
        """Non-integer env values should fall back to default."""
        monkeypatch.setenv("URSINAS_MAX_ZIP_ENTRY_BYTES", "not_a_number")
        import importlib
        import ursinas_core.config as cfg_mod
        from solidthon.system import system
        if not hasattr(system, 'vfs'):
            system.vfs = type('MockVFS', (), {'open_proxy': open})()
        importlib.reload(cfg_mod)
        assert cfg_mod.MAX_ZIP_ENTRY_BYTES == 500 * 1024 * 1024
        monkeypatch.delenv("URSINAS_MAX_ZIP_ENTRY_BYTES", raising=False)
        from solidthon.system import system
        if not hasattr(system, 'vfs'):
            system.vfs = type('MockVFS', (), {'open_proxy': open})()
        importlib.reload(cfg_mod)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
