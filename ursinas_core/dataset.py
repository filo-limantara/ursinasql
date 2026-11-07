# HMAC-SHA256: 044c91f2cee7f42688b194b46f4872f11c5096cbf534cca10d8901131601dac9
from __future__ import annotations
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy
system.watchdog.start(60.0, 50.0)
system.enter_sandbox()
try:

    class SolidthonLoopLimitExceeded(Exception):
        pass
    '\n    ursinas_core.dataset\n    ~~~~~~~~~~~~~~~~~~~~\n    UrsinasDataset — A PyTorch Dataset backed by BaseStorageEngine.\n    \n    This module bridges the storage layer and torch training loops:\n        1. UrsinasDataset: a torch.utils.data.IterableDataset that yields\n           partitions from any BaseStorageEngine (file or remote VFS).\n        2. Uses LookaheadBuffer for latency hiding during training.\n        3. Supports column selection (projection pushdown).\n    \n    Design Decisions:\n        - IterableDataset (not map-style) because partitions are variable-size\n          and we stream sequentially.\n        - Each __iter__ yields individual rows as dicts, or full partition\n          dicts if batch_mode=True.\n        - torch is lazily imported — this module can be imported without torch\n          installed (it will fail at runtime if torch is not available).\n    \n    This module has ZERO hard external dependencies in the module body.\n    torch is required only at runtime when constructing the dataset.\n    '
    from typing import Any, Dict, Iterator, List, Optional, Sequence, Union
    from .storage import BaseStorageEngine, PartitionInfo
    from .prefetch import LookaheadBuffer

    class UrsinasDataset:
        """A PyTorch-compatible IterableDataset backed by BaseStorageEngine.
    
        Usage:
            from torch.utils.data import DataLoader
    
            engine = FileStorageEngine()
            ds = UrsinasDataset(engine, "file://data.urs", columns=["x", "y"])
            loader = DataLoader(ds, batch_size=None)  # batch_size=None for pre-batched
    
            for batch in loader:
                # batch is a dict: {"x": Tensor, "y": Tensor}
                model(batch["x"])
    
        Modes:
            - batch_mode=True (default): yields full partitions as {col: Tensor}.
              Use with DataLoader(batch_size=None).
            - batch_mode=False: yields individual rows as {col: scalar_Tensor}.
              Use with DataLoader(batch_size=32).
        """

        def __init__(self, engine: BaseStorageEngine, uri: str, columns: Optional[List[str]]=None, batch_mode: bool=True, prefetch_count: int=3, max_workers: int=2):
            """
            Args:
                engine:         Any BaseStorageEngine instance.
                uri:            Resource URI.
                columns:        Optional column subset (projection pushdown).
                batch_mode:     If True, yield full partitions. If False, yield rows.
                prefetch_count: Partitions to prefetch ahead.
                max_workers:    Thread pool size for prefetching.
            """
            self._engine = engine
            self._uri = uri
            self._columns = columns
            self._batch_mode = batch_mode
            self._prefetch_count = prefetch_count
            self._max_workers = max_workers
            self._partitions: Optional[List[PartitionInfo]] = None
            self._metadata = None

        def _ensure_partitions(self) -> List[PartitionInfo]:
            """Lazy partition discovery."""
            if self._partitions is None:
                self._metadata = self._engine.get_metadata(self._uri)
                self._partitions = self._engine.list_partitions(self._uri)
            return self._partitions

        @property
        def partition_count(self) -> int:
            return len(self._ensure_partitions())

        @property
        def metadata(self):
            self._ensure_partitions()
            return self._metadata

        def __len__(self) -> int:
            """Returns the number of partitions (not rows)."""
            return self.partition_count

        def __iter__(self) -> Iterator[Dict[str, Any]]:
            """Iterate over partitions with prefetching.
    
            In batch_mode=True: yields {col_name: list_of_values} per partition.
            In batch_mode=False: yields {col_name: value} per row.
            """
            partitions = self._ensure_partitions()
            if not partitions:
                return
            buffer = LookaheadBuffer(self._engine, self._uri, partitions, columns=self._columns, prefetch_count=self._prefetch_count, max_workers=self._max_workers)
            try:
                for partition_data in buffer:
                    if self._batch_mode:
                        yield partition_data
                    else:
                        col_names = list(partition_data.keys())
                        if not col_names:
                            continue
                        n_rows = len(partition_data[col_names[0]])
                        for i in range(n_rows):
                            yield {col: partition_data[col][i] for col in col_names}
            finally:
                buffer.shutdown()

        def to_torch_dataset(self) -> 'torch.utils.data.IterableDataset':
            """Wrap as a proper torch IterableDataset.
    
            Returns:
                A torch.utils.data.IterableDataset instance.
            """
            import torch
            from torch.utils.data import IterableDataset
            outer = self

            class _TorchWrapper(IterableDataset):

                def __iter__(self):
                    for batch in outer:
                        if outer._batch_mode:
                            yield {k: torch.tensor(v, dtype=torch.float32) if not isinstance(v[0], str) else v for k, v in batch.items()}
                        else:
                            yield batch
            return _TorchWrapper()
finally:
    system.watchdog.stop()
    system.exit_sandbox()