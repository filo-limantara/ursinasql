'\n    ursinas_core.vfs_engine\n    ~~~~~~~~~~~~~~~~~~~~~~~\n    VfsStorageEngine — Remote data access via HTTP Range Requests.\n    Solidified for strict memory protection.\n    '
import io
import json
import time
import random
from typing import Any, BinaryIO, Dict, List, Optional, Union
from solidthon.system import system
system.exit_sandbox()
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError
system.enter_sandbox()
from .interfaces import TableMetadata, PartitionInfo, ColumnSchema, ColumnType
from solidthon.core import solid
from .protocols import IVirtualFileSystem
_MAX_RETRIES = 3
_BASE_BACKOFF_S = 0.5
_MAX_BACKOFF_S = 8.0
_MAX_MANIFEST_BYTES = 10 * 1024 * 1024
_DEFAULT_TIMEOUT_S = 30
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}

class HttpStream:
    __slots__ = ('_url', '_offset', '_length', '_pos', '_timeout', '_closed')

    def __init__(self, url: str, offset: int, length: int, timeout: int=_DEFAULT_TIMEOUT_S):
        self._url = url
        self._offset = offset
        self._length = length
        self._pos = 0
        self._timeout = timeout
        self._closed = False

    def read(self, n: int=-1) -> bytes:
        if self._closed:
            raise ValueError('I/O operation on closed stream')
        if n == -1:
            n = self._length - self._pos
        n = min(n, self._length - self._pos)
        if n <= 0:
            return b''
        start = self._offset + self._pos
        end = start + n - 1
        data = _http_get_range(self._url, start, end, timeout=self._timeout)
        self._pos += len(data)
        return data

    def seek(self, offset: int, whence: int=0) -> int:
        if self._closed:
            raise ValueError('I/O operation on closed stream')
        if whence == 0:
            self._pos = offset
        elif whence == 1:
            self._pos += offset
        elif whence == 2:
            self._pos = self._length + offset
        else:
            raise ValueError(f'Invalid whence value: {whence}')
        self._pos = max(0, min(self._length, self._pos))
        return self._pos

    def tell(self) -> int:
        return self._pos

    def close(self) -> None:
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

def _http_get_range(url: str, start: int, end: int, timeout: int=_DEFAULT_TIMEOUT_S, max_retries: int=_MAX_RETRIES) -> bytes:
    req = Request(url)
    req.add_header('Range', f'bytes={start}-{end}')
    req.add_header('User-Agent', 'URSINAS-VFS/1.0')
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            with urlopen(req, timeout=timeout) as resp:
                if resp.status not in (200, 206):
                    raise HTTPError(url, resp.status, f'Unexpected status {resp.status}', resp.headers, resp)
                expected_len = end - start + 1
                if resp.status == 200 and start > 0:
                    bytes_to_skip = start
                    chunk_size = 8 * 1024 * 1024
                    for _solidthon_iter in range(100000):
                        if not bytes_to_skip > 0:
                            break
                        skip_len = min(bytes_to_skip, chunk_size)
                        chunk = resp.read(skip_len)
                        if not chunk:
                            raise EOFError('Unexpected EOF while skipping bytes')
                        bytes_to_skip -= len(chunk)
                    else:
                        raise SolidthonLoopLimitExceeded('Loop limit of 100000 exceeded.')
                return resp.read(expected_len)
        except HTTPError as e:
            if e.code in _RETRYABLE_STATUS:
                last_error = e
            else:
                raise
        except (URLError, TimeoutError, OSError) as e:
            last_error = e
        if attempt < max_retries:
            delay = min(_BASE_BACKOFF_S * 2 ** attempt + random.uniform(0, 0.5), _MAX_BACKOFF_S)
            time.sleep(delay)
    raise ConnectionError(f'Failed to fetch {url} range [{start}-{end}] after {max_retries + 1} attempts: {last_error}')

def _http_get_full(url: str, timeout: int=_DEFAULT_TIMEOUT_S, max_bytes: int=_MAX_MANIFEST_BYTES, max_retries: int=_MAX_RETRIES) -> bytes:
    req = Request(url)
    req.add_header('User-Agent', 'URSINAS-VFS/1.0')
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            with urlopen(req, timeout=timeout) as resp:
                content_length = resp.headers.get('Content-Length')
                if content_length and int(content_length) > max_bytes:
                    raise ValueError(f'Response size {content_length} exceeds limit of {max_bytes} bytes')
                data = resp.read(max_bytes + 1)
                if len(data) > max_bytes:
                    raise ValueError(f'Response exceeded {max_bytes} byte limit')
                return data
        except HTTPError as e:
            if e.code in _RETRYABLE_STATUS:
                last_error = e
            else:
                raise
        except (URLError, TimeoutError, OSError) as e:
            last_error = e
        if attempt < max_retries:
            delay = min(_BASE_BACKOFF_S * 2 ** attempt + random.uniform(0, 0.5), _MAX_BACKOFF_S)
            time.sleep(delay)
    raise ConnectionError(f'Failed to fetch {url} after {max_retries + 1} attempts: {last_error}')

@solid
class VfsStorageEngine(IVirtualFileSystem):

    @classmethod
    def _invariants(cls) -> bool:
        return True

    @classmethod
    def __solid_init__(cls, timeout: int=_DEFAULT_TIMEOUT_S, max_retries: int=_MAX_RETRIES):
        obj = object.__new__(cls)
        obj.timeout = timeout
        obj.max_retries = max_retries
        obj._metadata_cache = {}
        return obj

    @property
    def name(self) -> str:
        return 'vfs'

    @property
    def protocol(self) -> str:
        return 'https'

    def _validate_url(self, uri: str) -> str:
        url = uri.strip()
        if not url.startswith('https://'):
            if url.startswith('http://'):
                raise ValueError('VfsStorageEngine requires HTTPS for security.')
            url = f'https://{url}'
        from urllib.parse import urlparse
        import socket
        import ipaddress
        from .config import ALLOWED_IPS
        parsed = urlparse(url)
        hostname = parsed.hostname
        if not hostname:
            raise ValueError(f'Invalid URL: {url}')
        try:
            ip = socket.gethostbyname(hostname)
        except socket.gaierror:
            raise ValueError(f'Could not resolve hostname: {hostname}')
        allowed_list = [x.strip() for x in ALLOWED_IPS.split(',') if x.strip()]
        if ip not in allowed_list and hostname not in allowed_list:
            ip_obj = ipaddress.ip_address(ip)
            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_multicast:
                raise ValueError(f'SSRF blocked: Resolved IP {ip} for {hostname} is restricted.')
        return url

    def _manifest_url(self, uri: str) -> str:
        base = self._validate_url(uri).rstrip('/')
        if base.endswith('/manifest.json'):
            return base
        return f'{base}/manifest.json'

    def _partition_url(self, uri: str, partition_id: Union[int, str]) -> str:
        base = self._validate_url(uri).rstrip('/')
        if base.endswith('/manifest.json'):
            base = base.rsplit('/manifest.json', 1)[0]
        return f'{base}/part_{partition_id}.parquet'

    def get_metadata(self, uri: str) -> TableMetadata:
        cache_key = uri.strip()
        if cache_key in self._metadata_cache:
            return self._metadata_cache[cache_key]
        manifest_url = self._manifest_url(uri)
        raw = _http_get_full(manifest_url, timeout=self.timeout, max_retries=self.max_retries)
        meta_data = json.loads(raw)
        if meta_data.get('schema_version', '').startswith('2'):
            meta_section = meta_data.get('meta', {})
            columns_data = meta_data.get('columns', [])
            partitions_data = meta_data.get('partitions', [])
            dictionaries_data = meta_data.get('dictionaries', {})
        else:
            meta_section = meta_data
            columns_data = meta_data.get('columns', [])
            partitions_data = meta_data.get('extra', {}).get('partitions', [])
            dictionaries_data = meta_data.get('dictionaries', {})
        columns = tuple((ColumnSchema.__solid_init__(name=c['name'], dtype=ColumnType(c.get('dtype', 'float32')), nullable=c.get('nullable', False), dictionary_id=c.get('dictionary_id', '')) for c in columns_data))
        result = TableMetadata.__solid_init__(columns=columns, row_count=meta_section.get('row_count', 0), size_bytes=meta_section.get('size_bytes', 0), partition_count=meta_section.get('partition_count', 0), dictionaries=dictionaries_data, extra={'partitions': partitions_data})
        self._metadata_cache[cache_key] = result
        return result

    def list_partitions(self, uri: str) -> List[PartitionInfo]:
        meta = self.get_metadata(uri)
        partition_data = meta.extra.get('partitions', [])
        return [PartitionInfo.__solid_init__(partition_id=p['id'], row_count=p.get('row_count', 0), byte_offset=p.get('byte_offset', 0), byte_length=p.get('byte_length', 0), row_group_idx=p.get('row_group_idx', -1), extra=p.get('extra', {})) for p in partition_data]

    def open_stream(self, uri: str, offset: int=0, length: int=-1) -> BinaryIO:
        url = self._validate_url(uri)
        if length == -1:
            data = _http_get_full(url, timeout=self.timeout, max_retries=self.max_retries)
            buf = io.BytesIO(data)
            buf.seek(offset)
            return buf
        return HttpStream(url, offset, length, timeout=self.timeout)

    def read_partition(self, uri: str, partition_id: Union[int, str], columns: Any=None) -> Dict[str, Any]:
        part_url = self._partition_url(uri, partition_id)
        raw = _http_get_full(part_url, timeout=self.timeout, max_bytes=500 * 1024 * 1024, max_retries=self.max_retries)
        import pyarrow.parquet as pq
        table = pq.read_table(io.BytesIO(raw), columns=columns)
        return table.to_pydict()

    def write_table(self, uri: str, data: Dict[str, Any], metadata: Any=None, mode: str='overwrite') -> None:
        raise PermissionError('VfsStorageEngine is read-only.')

    def close(self) -> None:
        self._metadata_cache.clear()
