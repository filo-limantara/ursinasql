'\n    ursinas_core.file_engine\n    ~~~~~~~~~~~~~~~~~~~~~~~\n    FileStorageEngine — High-performance local storage implementation using mmap and ZIP.\n    Solidified for strict memory protection.\n    '
from solidthon.system import system
system.exit_sandbox()
import os
import json
import zipfile
import mmap
system.enter_sandbox()
from typing import Any, Dict, List, Optional, Union, BinaryIO
from .interfaces import TableMetadata, PartitionInfo, ColumnSchema, ColumnType
from .uri import validate_path
from .global_dict import GlobalDictionaryRegistry
from .config import MAX_ZIP_ENTRY_BYTES, ZIP_READ_CHUNK_BYTES
from solidthon.core import solid, factory
from .protocols import IStorageEngine

class MmapStream:
    __slots__ = ('_mmap', '_file', '_pos', '_start', '_end', '_closed')

    def __init__(self, mm: mmap.mmap, f, offset: int, length: int):
        self._mmap = mm
        self._file = f
        self._pos = offset
        self._start = offset
        self._end = offset + length
        self._closed = False

    def read(self, n: int=-1) -> bytes:
        if self._closed:
            raise ValueError('I/O operation on closed stream')
        if n == -1:
            n = self._end - self._pos
        n = min(n, self._end - self._pos)
        if n <= 0:
            return b''
        data = self._mmap[self._pos:self._pos + n]
        self._pos += n
        return data

    def seek(self, offset: int, whence: int=0) -> int:
        if self._closed:
            raise ValueError('I/O operation on closed stream')
        if whence == 0:
            self._pos = self._start + offset
        elif whence == 1:
            self._pos += offset
        elif whence == 2:
            self._pos = self._end + offset
        else:
            raise ValueError(f'Invalid whence value: {whence}')
        self._pos = max(self._start, min(self._end, self._pos))
        return self._pos - self._start

    def tell(self) -> int:
        return self._pos - self._start

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._mmap.close()
            finally:
                self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

@solid
class FileStorageEngine(IStorageEngine):

    @classmethod
    def _invariants(cls) -> bool:
        return True

    @classmethod
    def __solid_init__(cls, root_dir: str=None):
        obj = object.__new__(cls)
        obj.root_dir = root_dir or os.getcwd()
        return obj

    @property
    def name(self) -> str:
        return 'file'

    @property
    def protocol(self) -> str:
        return 'file'

    def _resolve_local_path(self, uri: str) -> str:
        path = uri.replace('file://', '')
        path = validate_path(path)
        resolved = os.path.normpath(os.path.join(self.root_dir, path))
        root_prefix = os.path.normpath(self.root_dir) + os.sep
        root_exact = os.path.normpath(self.root_dir)
        if resolved != root_exact and (not resolved.startswith(root_prefix)):
            raise ValueError(f'Sandbox escape blocked: resolved path {resolved!r} is outside root_dir {self.root_dir!r}')
        return resolved

    def get_metadata(self, uri: str) -> TableMetadata:
        path = self._resolve_local_path(uri)
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path, 'r') as z:
                if 'manifest.json' not in z.namelist():
                    raise FileNotFoundError(f'No manifest.json found in {uri}')
                with z.open('manifest.json') as f:
                    meta_data = json.load(f)
        else:
            manifest_path = os.path.join(path, 'manifest.json')
            if not os.path.exists(manifest_path):
                raise FileNotFoundError(f'No manifest.json found at {manifest_path}')
            import io
            with io.open(manifest_path, 'r') as f:
                meta_data = json.load(f)
        if 'schema_version' in meta_data and meta_data.get('schema_version', '').startswith('2'):
            meta_section = meta_data.get('meta', {})
            columns_data = meta_data.get('columns', [])
            partitions_data = meta_data.get('partitions', [])
            dictionaries_data = meta_data.get('dictionaries', {})
        else:
            meta_section = meta_data
            columns_data = meta_data.get('columns', [])
            partitions_data = meta_data.get('extra', {}).get('partitions', [])
            dictionaries_data = meta_data.get('dictionaries', {})
        cols = []
        for c in columns_data:
            dtype_str = c.get('dtype', 'float32')
            if dtype_str.startswith('ColumnType.'):
                dtype_str = dtype_str.split('.')[-1].lower()
            cols.append(ColumnSchema.__solid_init__(name=c['name'], dtype=ColumnType(dtype_str), nullable=c.get('nullable', False), dictionary_id=c.get('dictionary_id', '')))
        columns = tuple(cols)
        return TableMetadata.__solid_init__(columns=columns, row_count=meta_section.get('row_count', 0), size_bytes=meta_section.get('size_bytes', 0), partition_count=meta_section.get('partition_count', 0), dictionaries=dictionaries_data, extra={'partitions': partitions_data})

    def list_partitions(self, uri: str) -> List[PartitionInfo]:
        meta = self.get_metadata(uri)
        partition_data = meta.extra.get('partitions', [])
        return [PartitionInfo.__solid_init__(partition_id=p['id'], row_count=p.get('row_count', 0), byte_offset=p.get('byte_offset', 0), byte_length=p.get('byte_length', 0), row_group_idx=p.get('row_group_idx', -1), extra=p.get('extra', {})) for p in partition_data]

    def open_stream(self, uri: str, offset: int=0, length: int=-1) -> BinaryIO:
        path = self._resolve_local_path(uri)
        import io
        f = io.open(path, 'rb')
        try:
            file_size = os.path.getsize(path)
            if file_size == 0:
                f.close()
                raise ValueError(f'Cannot mmap empty file: {path}')
            if length == -1:
                length = file_size - offset
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        except Exception:
            f.close()
            raise
        return MmapStream(mm, f, offset, length)

    def read_partition(self, uri: str, partition_id: Union[int, str], columns: Any=None) -> Dict[str, Any]:
        path = self._resolve_local_path(uri)
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path, 'r') as z:
                entry_name = f'part_{partition_id}.parquet'
                if entry_name not in z.namelist():
                    raise FileNotFoundError(f"Partition '{entry_name}' not found in {uri}")
                raw_bytes = self._safe_zip_read(z, entry_name)
                import pyarrow.parquet as pq
                import io
                table = pq.read_table(io.BytesIO(raw_bytes), columns=columns)
                return table.to_pydict()
        else:
            entry_path = os.path.join(path, f'part_{partition_id}.parquet')
            if not os.path.exists(entry_path):
                raise FileNotFoundError(f'Partition file not found: {entry_path}')
            import pyarrow.parquet as pq
            table = pq.read_table(entry_path, columns=columns)
            return table.to_pydict()

    @factory
    def write_table(self, uri: str, data: Dict[str, Any], metadata: Any=None, mode: str='overwrite') -> None:
        path = self._resolve_local_path(uri)
        import pyarrow as pa
        import pyarrow.parquet as pq
        import io
        dict_registry = None
        if metadata and metadata.dictionaries:
            dict_registry = GlobalDictionaryRegistry.from_manifest(metadata.dictionaries)
        write_data = dict(data)
        if dict_registry and metadata:
            for col_schema in metadata.columns:
                if col_schema.dictionary_id and col_schema.name in write_data:
                    dict_id = col_schema.dictionary_id
                    if dict_id in dict_registry:
                        write_data[col_schema.name] = dict_registry.encode_column(dict_id, write_data[col_schema.name])
        table = pa.Table.from_pydict(write_data)
        if mode == 'overwrite' and os.path.exists(path):
            if os.path.isdir(path):
                import shutil
                shutil.rmtree(path)
            else:
                os.remove(path)
        manifest_dict = self._build_manifest(table, metadata, dict_registry)
        if path.endswith('.urs'):
            with zipfile.ZipFile(path, 'w', zipfile.ZIP_STORED) as z:
                buf = io.BytesIO()
                pq.write_table(table, buf)
                z.writestr('part_0.parquet', buf.getvalue())
                z.writestr('manifest.json', json.dumps(manifest_dict, indent=2))
        else:
            os.makedirs(path, exist_ok=True)
            pq.write_table(table, os.path.join(path, 'part_0.parquet'))
            manifest_path = os.path.join(path, 'manifest.json')
            import io
            with io.open(manifest_path, 'w') as f:
                json.dump(manifest_dict, f, indent=2)

    @staticmethod
    def _safe_zip_read(z: zipfile.ZipFile, entry_name: str, max_bytes: int=MAX_ZIP_ENTRY_BYTES, chunk_size: int=ZIP_READ_CHUNK_BYTES) -> bytes:
        chunks: list[bytes] = []
        total = 0
        with z.open(entry_name) as f:
            for _solidthon_iter in range(100000):
                if not True:
                    break
                chunk = f.read(chunk_size)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(f"'{entry_name}' exceeds {max_bytes:,} byte limit ")
                chunks.append(chunk)
            else:
                raise SolidthonLoopLimitExceeded('Loop limit of 100000 exceeded.')
        return b''.join(chunks)

    def _build_manifest(self, table, metadata: Any, dict_registry: Any) -> dict:
        from .manifest import ManifestV2
        manifest = ManifestV2()
        manifest.set_table_meta(row_count=table.num_rows, partition_count=1, size_bytes=table.nbytes)
        if metadata and metadata.columns:
            for col_schema in metadata.columns:
                manifest.add_column(name=col_schema.name, dtype=col_schema.dtype, nullable=col_schema.nullable, dictionary_id=col_schema.dictionary_id)
        else:
            for name in table.schema.names:
                manifest.add_column(name=name, dtype=str(table.schema.field(name).type))
        manifest.add_partition(0, row_count=table.num_rows, row_group_idx=0)
        if dict_registry:
            manifest.set_dictionaries(dict_registry.to_manifest())
        elif metadata and metadata.dictionaries:
            manifest.set_dictionaries(metadata.dictionaries)
        return manifest.to_dict()

    def close(self) -> None:
        pass
