'\n    ursinas_core.prefetch\n    ~~~~~~~~~~~~~~~~~~~~~\n    Look-ahead Buffer and Sync/Async Bridge for hiding I/O latency.\n    Solidified for strict memory protection.\n    '
from solidthon.system import system
system.exit_sandbox()
from concurrent.futures import ThreadPoolExecutor, Future, as_completed
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Union
system.enter_sandbox()
from solidthon.runtime import TransactionManager
from .interfaces import PartitionInfo
from .config import MAX_WORKERS
from solidthon.core import solid
from .protocols import IPrefetchBuffer

def sync_read_partitions(engine: Any, uri: str, partition_ids: Sequence[Union[int, str]], columns: Any=None, max_workers: int=4) -> List[Dict[str, Any]]:
    actual_workers = min(max_workers, MAX_WORKERS)
    if not partition_ids:
        return []
    if len(partition_ids) == 1:
        return [engine.read_partition(uri, partition_ids[0], columns=columns)]
    results: List[Optional[Dict[str, Any]]] = [None] * len(partition_ids)
    errors: List[Optional[Exception]] = [None] * len(partition_ids)
    with ThreadPoolExecutor(max_workers=min(actual_workers, len(partition_ids))) as pool:
        future_to_idx = {}
        for i, pid in enumerate(partition_ids):
            future = pool.submit(engine.read_partition, uri, pid, columns)
            future_to_idx[future] = i
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                results[idx] = future.result()
            except Exception as e:
                errors[idx] = e
    for i, err in enumerate(errors):
        if err is not None:
            raise RuntimeError(f'Failed to read partition {partition_ids[i]}: {err}') from err
    return results

@solid
class LookaheadBuffer(IPrefetchBuffer):

    @classmethod
    def _invariants(cls) -> bool:
        return True

    @classmethod
    def __solid_init__(cls, engine: Any, uri: str, partitions: Sequence[PartitionInfo], columns: Any=None, prefetch_count: int=3, max_workers: int=2):
        obj = object.__new__(cls)
        obj.engine = engine
        obj.uri = uri
        obj.partitions = list(partitions)
        obj.columns = columns
        obj.prefetch_count = max(1, prefetch_count)
        obj.pool = ThreadPoolExecutor(max_workers=min(max_workers, MAX_WORKERS))
        obj._futures = {}
        obj._idx = 0
        obj._shutdown = False
        obj._submit_ahead()
        return obj

    def _submit_ahead(self) -> None:
        end = min(self._idx + self.prefetch_count, len(self.partitions))
        has_lock = hasattr(self, '__solid_lock__')
        for i in range(self._idx, end):
            if i not in self._futures:
                p = self.partitions[i]
                if has_lock:
                    with TransactionManager.acquire_atomic([self], []):
                        self._futures[i] = self.pool.submit(self.engine.read_partition, self.uri, p.partition_id, self.columns)
                else:
                    self._futures[i] = self.pool.submit(self.engine.read_partition, self.uri, p.partition_id, self.columns)

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return self

    def __next__(self) -> Dict[str, Any]:
        if self._idx >= len(self.partitions):
            raise StopIteration
        with TransactionManager.acquire_atomic([self], []):
            future = self._futures.pop(self._idx)
        try:
            result = future.result()
        except Exception as e:
            pid = self.partitions[self._idx].partition_id
            raise RuntimeError(f'Prefetch failed for partition {pid}: {e}') from e
        with TransactionManager.acquire_atomic([self], []):
            self._idx += 1
        self._submit_ahead()
        return result

    def __len__(self) -> int:
        return len(self.partitions)

    @property
    def progress(self) -> float:
        if not self.partitions:
            return 1.0
        return self._idx / len(self.partitions)

    def shutdown(self) -> None:
        if self._shutdown:
            return
        with TransactionManager.acquire_atomic([self], []):
            self._shutdown = True
            for future in self._futures.values():
                future.cancel()
            self._futures.clear()
        self.pool.shutdown(wait=False)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.shutdown()

    def __del__(self):
        if not getattr(self, 'rw__shutdown', True):
            self.shutdown()
