from __future__ import annotations
import os
# HMAC-SHA256: d453c7484594f147a3427880f013f257156d8299781eb21cb644909689cae89d
from solidthon.runtime import TransactionManager
from solidthon.system import system
open = system.vfs.open_proxy
mem_limit = float(os.environ.get('URSINA_TEST_MEM', '50.0'))
system.watchdog.start(60.0, mem_limit)
system.enter_sandbox()
try:

    class SolidthonLoopLimitExceeded(Exception):
        pass
    from typing import TYPE_CHECKING
    import importlib
    import sys
    __version__ = '0.7.0-beta'
    if TYPE_CHECKING:
        import torch
        import torch.nn as nn
        import pandas as pd
        import numpy as np
        import xxhash
        import ursina_torch.ssa as ps
    else:

        class LazyProxy:

            def __init__(self, name):
                self._name = name
                self._mod = None

            def _load(self):
                if not self._mod:
                    self._mod = importlib.import_module(self._name)
                return self._mod

            def __getattr__(self, item):
                return getattr(self._load(), item)
        torch = LazyProxy('torch')
        nn = LazyProxy('torch.nn')
        pd = LazyProxy('pandas')
        np = LazyProxy('numpy')
        xxhash = LazyProxy('xxhash')
        ps = LazyProxy('ursina_torch.ssa')
    from typing import Union, List, Optional, Any
    from dataclasses import dataclass, field
    from .normalizers import StableCrossEntropyLoss

    class InplaceLinear(torch.nn.Linear):

        def __init__(self, in_features, out_features, bias=True, device=None, dtype=None, init_layer=None):
            super().__init__(in_features, out_features, bias, device, dtype)
            if init_layer is not None:
                if hasattr(init_layer, 'weight'):
                    self.weight = init_layer.weight
                if hasattr(init_layer, 'bias'):
                    self.bias = init_layer.bias

    def setup_inductor_environment() -> bool:
        """
        Cross-platform compiler setup for PyTorch Inductor.
        Discovers C++ compiler (gcc/clang on Linux/Mac, MSVC vcvars on Windows).
        Returns True if available and configured.
        """
        import shutil
        if sys.platform in ("linux", "darwin"):
            return bool(shutil.which("gcc") or shutil.which("g++") or shutil.which("clang") or shutil.which("cc"))
        elif sys.platform == "win32":
            import subprocess
            from pathlib import Path
            try:
                os.makedirs(r"C:\tmp\triton", exist_ok=True)
                os.makedirs(r"C:\tmp\inductor", exist_ok=True)
                os.environ.setdefault("TRITON_CACHE_DIR", r"C:\tmp\triton")
                os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", r"C:\tmp\inductor")
            except Exception:
                pass
            if shutil.which("cl") and os.environ.get("INCLUDE"):
                return True
            known_candidates = [
                r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
                r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
                r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
                r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
                r"C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
                r"C:\Program Files (x86)\Microsoft Visual Studio\2019\Community\VC\Auxiliary\Build\vcvars64.bat",
            ]
            vcvars_path = None
            for cand in known_candidates:
                if os.path.exists(cand):
                    vcvars_path = cand
                    break
            if not vcvars_path:
                msvc_roots = [
                    Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio",
                    Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Microsoft Visual Studio",
                ]
                for root in msvc_roots:
                    if root.exists():
                        try:
                            vcvars_matches = list(root.glob("**/Auxiliary/Build/vcvars64.bat"))
                            if not vcvars_matches:
                                vcvars_matches = list(root.glob("**/Auxiliary/Build/vcvarsall.bat"))
                            if vcvars_matches:
                                vcvars_path = str(vcvars_matches[0])
                                break
                        except Exception:
                            pass
            if vcvars_path:
                try:
                    cmd = f'"{vcvars_path}" >nul 2>&1 && set'
                    out = subprocess.check_output(cmd, shell=True).decode("utf-8", errors="ignore")
                    for line in out.splitlines():
                        if "=" in line:
                            k, v = line.split("=", 1)
                            if k.upper() in ("PATH", "INCLUDE", "LIB", "LIBPATH"):
                                os.environ[k] = v
                    try:
                        import torch._dynamo
                        torch._dynamo.config.suppress_errors = True
                    except Exception:
                        pass
                    return True
                except Exception:
                    pass
        return False

    @dataclass
    class TrainingSpec:
        mode: str = 'train'
        optimizer: str = 'adam'
        optimizer_args: dict = field(default_factory=dict)
        lr: float = 0.01
        epochs: int = 100
        batch_size: int = None
        criterion: str = None
        weight_decay: float = 0.0
        l1_lambda: float = 0.0
        l2_lambda: float = 0.0
        use_fabric: bool = True
        accelerator: str = field(default_factory=lambda: os.environ.get("URSINA_ACCELERATOR", "auto"))
        devices: int = 1
        strategy: str = 'auto'
        callback: Any = None
        compile_model: bool = field(default_factory=setup_inductor_environment)
        compile_backend: str = 'inductor'
        compile_mode: str = 'default'
        strict_compile: bool = False
        grad_clip: float = None
        classtype: str = None
        loss_var_name: str = None

    class BaseEstimator:

        def __init__(self, training_spec: TrainingSpec=None, **kwargs):
            super().__init__()
            if training_spec is None:
                if kwargs:
                    training_spec = TrainingSpec(**kwargs)
                else:
                    raise ValueError('TrainingSpec is mandatory for BaseEstimator and its subclasses.')
            self.spec = training_spec
            self.epochs = self.spec.epochs
            self.batch_size = self.spec.batch_size
            self.callback = self.spec.callback
            self.use_fabric = self.spec.use_fabric
            self.accelerator = self.spec.accelerator
            self.devices = self.spec.devices
            self.strategy = self.spec.strategy
            self.fabric = None
            if self.use_fabric:
                try:
                    from lightning.fabric import Fabric
                    self.fabric = Fabric(accelerator=self.accelerator, devices=self.devices, strategy=self.strategy)
                except ImportError:
                    self.use_fabric = False
            self._optimizer = None
            self._criterion = None

        def _setup_training(self):
            params = [p for p in self.parameters() if p.requires_grad]
            opt_kwargs = self.spec.optimizer_args.copy()
            if 'lr' not in opt_kwargs and self.spec.lr is not None:
                opt_kwargs['lr'] = self.spec.lr
            if 'weight_decay' not in opt_kwargs and self.spec.weight_decay is not None:
                opt_kwargs['weight_decay'] = self.spec.weight_decay
            optimizer_name = self.spec.optimizer.lower()
            if optimizer_name == 'adam':
                self._optimizer = torch.optim.Adam(params, **opt_kwargs)
            elif optimizer_name == 'sgd':
                self._optimizer = torch.optim.SGD(params, **opt_kwargs)
            elif optimizer_name == 'adamw':
                self._optimizer = torch.optim.AdamW(params, **opt_kwargs)
            elif optimizer_name == 'rmsprop':
                self._optimizer = torch.optim.RMSprop(params, **opt_kwargs)
            elif hasattr(torch.optim, self.spec.optimizer):
                OptClass = getattr(torch.optim, self.spec.optimizer)
                self._optimizer = OptClass(params, **opt_kwargs)
            else:
                raise ValueError(f'Unknown optimizer: {self.spec.optimizer}')
            self._setup_fabric(model_handle=self, optimizer=self._optimizer)
            if not self.use_fabric:
                model_handle = self
                if self.spec.compile_model:
                    model_handle = torch.compile(model_handle, backend=self.spec.compile_backend, mode=self.spec.compile_mode, fullgraph=self.spec.strict_compile)
                self._execution_model_container = [model_handle]

        def _setup_fabric(self, model_handle=None, optimizer=None):
            if hasattr(self, '_execution_model_container') and len(self._execution_model_container) > 0 and (self._execution_model_container[0] != self):
                return
            if self.use_fabric:
                if self.fabric is None:
                    try:
                        from lightning.fabric import Fabric
                        self.fabric = Fabric(accelerator=self.accelerator, devices=self.devices, strategy=self.strategy)
                    except ImportError:
                        self.use_fabric = False
                        return
                self.fabric.launch()
                if self.spec.compile_model:
                    try:
                        model_handle = torch.compile(model_handle, backend=self.spec.compile_backend, mode=self.spec.compile_mode, fullgraph=self.spec.strict_compile)
                    except Exception as e:
                        pass
                if optimizer is not None:
                    wrapped_model, self._optimizer = self.fabric.setup(model_handle, optimizer)
                else:
                    if hasattr(model_handle, 'to'):
                        try:
                            device = self.fabric.device
                            model_handle.to(device)
                            for name, m in model_handle.named_modules():
                                if hasattr(m, 'to'):
                                    m.to(device)
                            if 'cuda' in str(device).lower() and hasattr(model_handle, 'cuda'):
                                model_handle.cuda(device)
                            try:
                                next(model_handle.parameters())
                            except StopIteration:
                                if hasattr(model_handle, '_modules'):
                                    for name, child in model_handle._modules.items():
                                        if hasattr(child, 'to'):
                                            child.to(device)
                        except Exception as e:
                            pass
                    wrapped_model = self.fabric.setup(model_handle)
                    if hasattr(wrapped_model, 'to'):
                        wrapped_model.to(self.fabric.device)
                self._execution_model_container = [wrapped_model]

        def _train_loop(self, X, y):
            self.train()
            self.loss_history = []
            if X is None and y is None:
                for epoch in range(self.epochs):
                    self._optimizer.zero_grad()
                    model = self._execution_model_container[0]
                    outputs = model(None)
                    loss = outputs[1] if isinstance(outputs, tuple) else outputs
                    if self.use_fabric:
                        self.fabric.backward(loss)
                        if self.spec.grad_clip:
                            self.fabric.clip_gradients(model, self._optimizer, max_norm=self.spec.grad_clip)
                    else:
                        loss.backward()
                        if self.spec.grad_clip:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=self.spec.grad_clip)
                    self._optimizer.step()
                    self.loss_history.append(loss.detach())
                    if self.callback:
                        self.callback(epoch, self, loss)
                if self.loss_history:
                    self.loss_history = [l.item() if hasattr(l, 'item') else float(l) for l in self.loss_history]
                return
            if hasattr(X, 'to_tensor'):
                X = X.to_tensor()
            if hasattr(y, 'to_tensor'):
                y = y.to_tensor()
            if self.use_fabric:
                if not isinstance(X, torch.Tensor) and (not isinstance(X, (list, tuple))):
                    X = torch.tensor(X, dtype=torch.float32)
                if not isinstance(y, torch.Tensor):
                    dtype = torch.long if isinstance(self, BaseClassifier) else torch.float32
                    y = torch.tensor(y, dtype=dtype)
                X = self.fabric.to_device(X)
                y = self.fabric.to_device(y)
            else:
                if not isinstance(X, torch.Tensor) and (not isinstance(X, (list, tuple))):
                    X = torch.tensor(X, dtype=torch.float32)
                if not isinstance(y, torch.Tensor):
                    dtype = torch.long if isinstance(self, BaseClassifier) else torch.float32
                    y = torch.tensor(y, dtype=dtype)
            for epoch in range(self.epochs):
                self._optimizer.zero_grad()
                model = self._execution_model_container[0]
                if isinstance(X, (list, tuple)):
                    outputs = model(*X)
                else:
                    outputs = model(X)
                loss = self._criterion(outputs, y)
                if self.use_fabric:
                    self.fabric.backward(loss)
                    if self.spec.grad_clip:
                        self.fabric.clip_gradients(model, self._optimizer, max_norm=self.spec.grad_clip)
                else:
                    loss.backward()
                    if self.spec.grad_clip:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=self.spec.grad_clip)
                self._optimizer.step()
                self.loss_history.append(loss.detach())
                if self.callback:
                    self.callback(epoch, self, loss)
            if self.loss_history:
                self.loss_history = [l.item() if hasattr(l, 'item') else float(l) for l in self.loss_history]

        def get_params(self, deep=True):
            from sklearn.base import _get_params
            return _get_params(self, deep=deep)

        def set_params(self, **params):
            from sklearn.base import _set_params
            return _set_params(self, **params)

    class BaseClassifier(BaseEstimator):
        _estimator_type = 'classifier'

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.class_weight = kwargs.get('class_weight', None)
            if self.spec.criterion is None:
                self.spec.criterion = 'cross_entropy'

        def fit(self, X, y, sample_weight=None):
            if X is None and y is None:
                self._setup_training()
                self._train_loop(None, None)
                return self
            if hasattr(X, 'to_tensor'):
                X = X.to_tensor()
            if hasattr(y, 'to_tensor'):
                y = y.to_tensor()
            self._setup_training()
            from torch.utils.data import DataLoader, TensorDataset
            batch_size = self.batch_size
            if isinstance(X, DataLoader):
                self.loader = X
            else:
                if not isinstance(X, (list, tuple)) and (not isinstance(X, torch.Tensor)):
                    X = torch.tensor(X, dtype=torch.float32)
                if not isinstance(y, torch.Tensor):
                    y = torch.tensor(y, dtype=torch.long)
                if isinstance(X, (list, tuple)):
                    if sample_weight is not None:
                        if hasattr(sample_weight, 'to_tensor'):
                            sample_weight = sample_weight.to_tensor()
                        if not isinstance(sample_weight, torch.Tensor):
                            sample_weight = torch.tensor(sample_weight, dtype=torch.float32)
                        dataset = TensorDataset(*X, y, sample_weight)
                        self._has_weight = True
                    else:
                        dataset = TensorDataset(*X, y)
                        self._has_weight = False
                    self._input_is_tuple = True
                else:
                    if sample_weight is not None:
                        if hasattr(sample_weight, 'to_tensor'):
                            sample_weight = sample_weight.to_tensor()
                        if not isinstance(sample_weight, torch.Tensor):
                            sample_weight = torch.tensor(sample_weight, dtype=torch.float32)
                        dataset = TensorDataset(X, y, sample_weight)
                        self._has_weight = True
                    else:
                        dataset = TensorDataset(X, y)
                        self._has_weight = False
                    self._input_is_tuple = False
                if batch_size is None:
                    batch_size = len(dataset)
                self.loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
            if self.use_fabric:
                self.loader = self.fabric.setup_dataloaders(self.loader)
            if self.spec.criterion in ['cross_entropy', 'stable_cross_entropy']:
                weight_tensor = None
                if self.class_weight is not None:
                    if isinstance(self.class_weight, list):
                        weight_tensor = torch.tensor(self.class_weight, dtype=torch.float32)
                    elif isinstance(self.class_weight, torch.Tensor):
                        weight_tensor = self.class_weight.float()
                    if self.use_fabric and weight_tensor is not None:
                        weight_tensor = self.fabric.to_device(weight_tensor)
                self._criterion = StableCrossEntropyLoss(weight=weight_tensor, reduction='none')
            elif self.spec.criterion == 'fast_cross_entropy':
                weight_tensor = None
                if self.class_weight is not None:
                    if isinstance(self.class_weight, list):
                        weight_tensor = torch.tensor(self.class_weight, dtype=torch.float32)
                    elif isinstance(self.class_weight, torch.Tensor):
                        weight_tensor = self.class_weight.float()
                    if self.use_fabric and weight_tensor is not None:
                        weight_tensor = self.fabric.to_device(weight_tensor)
                self._criterion = torch.nn.CrossEntropyLoss(weight=weight_tensor, reduction='none')
            else:
                self._criterion = torch.nn.NLLLoss(reduction='none')
            if self.spec.mode != 'eval':
                self._train_loop_with_loader()
            return self

        def _train_loop_with_loader(self):
            self.train()
            self.history = {'train_loss': []}
            for epoch in range(self.epochs):
                for batch in self.loader:
                    self._optimizer.zero_grad()
                    if self._input_is_tuple:
                        y = batch[-1]
                        X = batch[:-1]
                    else:
                        y = batch[-1]
                        X = batch[0]
                    if self.spec.criterion in ['cross_entropy', 'stable_cross_entropy', 'fast_cross_entropy']:
                        y = y.long()
                    if y.ndim > 1 and y.shape[-1] == 1 and (self.spec.criterion in ['cross_entropy', 'stable_cross_entropy', 'fast_cross_entropy']):
                        y = y.squeeze(-1)
                    model = self._execution_model_container[0]
                    if isinstance(X, (list, tuple)):
                        outputs = model(*X)
                    else:
                        outputs = model(X)
                    loss_per_sample = self._criterion(outputs, y)
                    loss = loss_per_sample.mean()
                    loss.backward()
                    if epoch == 0 or (epoch + 1) % 100 == 0:
                        grad_norms = {n: p.grad.abs().max().item() for n, p in self.named_parameters() if p.grad is not None}
                        print(f'DEBUG: Epoch {epoch + 1} Grad Max: {grad_norms}')
                    self._optimizer.step()
                self.history['train_loss'].append(loss.item())
                if (epoch + 1) % 10 == 0 or epoch == 0:
                    print(f'Epoch {epoch + 1}/{self.epochs}, Loss: {loss.item():.6f}')
                if self.callback:
                    self.callback(epoch, self, loss)

        def predict(self, X):
            if hasattr(X, 'to_tensor'):
                X = X.to_tensor()
            self.eval()
            if not isinstance(X, (list, tuple)) and (not isinstance(X, torch.Tensor)):
                X = torch.tensor(X, dtype=torch.float32)
            self._setup_fabric(model_handle=self)
            if not hasattr(self, '_execution_model_container'):
                self._execution_model_container = [self]
            with torch.no_grad():
                if self.use_fabric:
                    X = self.fabric.to_device(X)
                model = self._execution_model_container[0]
                if isinstance(X, (list, tuple)):
                    logits = model(*X)
                else:
                    logits = model(X)
                preds = torch.argmax(logits, dim=1)
            return preds.cpu().numpy()

        def predict_proba(self, X):
            if hasattr(X, 'to_tensor'):
                X = X.to_tensor()
            self.eval()
            if not isinstance(X, (list, tuple)) and (not isinstance(X, torch.Tensor)):
                X = torch.tensor(X, dtype=torch.float32)
            self._setup_fabric(model_handle=self)
            if not hasattr(self, '_execution_model_container'):
                self._execution_model_container = [self]
            with torch.no_grad():
                if self.use_fabric:
                    X = self.fabric.to_device(X)
                model = self._execution_model_container[0]
                if isinstance(X, (list, tuple)):
                    logits = model(*X)
                else:
                    logits = model(X)
                probs = torch.softmax(logits, dim=1)
            return probs.cpu().numpy()

        def score(self, X, y, sample_weight=None):
            import numpy as np
            if hasattr(y, 'to_tensor'):
                y = y.to_tensor()
            if hasattr(y, 'numpy'):
                y_np = y.detach().cpu().numpy()
            else:
                y_np = np.asarray(y)
            y_pred = self.predict(X)
            from sklearn.metrics import accuracy_score
            return accuracy_score(y_np, y_pred, sample_weight=sample_weight)

    class BaseRegressor(BaseEstimator):
        _estimator_type = 'regressor'

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            if self.spec.criterion is None:
                self.spec.criterion = 'mse'

        def fit(self, X, y, sample_weight=None):
            if X is None and y is None:
                self._setup_training()
                self._train_loop(None, None)
                return self
            if hasattr(X, 'to_tensor'):
                X = X.to_tensor()
            if hasattr(y, 'to_tensor'):
                y = y.to_tensor()
            self._setup_training()
            from torch.utils.data import DataLoader, TensorDataset
            batch_size = self.batch_size
            if not isinstance(X, (list, tuple)) and (not isinstance(X, torch.Tensor)):
                X = torch.tensor(X, dtype=torch.float32)
            if not isinstance(y, torch.Tensor):
                y = torch.tensor(y, dtype=torch.float32)
            if y.ndim == 1:
                y = y.unsqueeze(1)
            if isinstance(X, (list, tuple)):
                dataset = TensorDataset(*X, y)
                self._input_is_tuple = True
            else:
                dataset = TensorDataset(X, y)
                self._input_is_tuple = False
            if batch_size is None:
                batch_size = len(dataset)
            self.loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
            if self.use_fabric:
                self.loader = self.fabric.setup_dataloaders(self.loader)
            if self.spec.criterion == 'mse':
                self._criterion = torch.nn.MSELoss()
            else:
                self._criterion = torch.nn.L1Loss()
            if self.spec.mode != 'eval':
                self._train_loop_with_loader()
            return self

        def _train_loop_with_loader(self):
            self.train()
            for epoch in range(self.epochs):
                loss_accum = 0.0
                steps = 0
                for batch in self.loader:
                    self._optimizer.zero_grad()
                    if self._input_is_tuple:
                        y = batch[-1]
                        X = batch[:-1]
                    else:
                        y = batch[-1]
                        X = batch[0]
                    model = self._execution_model_container[0]
                    if isinstance(X, (list, tuple)):
                        outputs = model(*X)
                    else:
                        outputs = model(X)
                    loss = self._criterion(outputs, y)
                    loss_accum += loss.item()
                    steps += 1
                    loss.backward()
                    self._optimizer.step()
                if self.callback and steps > 0:
                    self.callback(epoch, self, torch.tensor(loss_accum / steps))
                if (epoch + 1) % 10 == 0 or epoch == 0:
                    print(f'Epoch {epoch + 1}/{self.epochs}, Loss: {loss_accum / steps:.6f}')

        def predict(self, X):
            if hasattr(X, 'to_tensor'):
                X = X.to_tensor()
            self.eval()
            if not isinstance(X, (list, tuple)) and (not isinstance(X, torch.Tensor)):
                X = torch.tensor(X, dtype=torch.float32)
            self._setup_fabric(model_handle=self)
            if not hasattr(self, '_execution_model_container'):
                self._execution_model_container = [self]
            with torch.no_grad():
                if self.use_fabric:
                    X = self.fabric.to_device(X)
                model = self._execution_model_container[0]
                if isinstance(X, (list, tuple)):
                    preds = model(*X)
                else:
                    preds = model(X)
            return preds.cpu().numpy()

        def score(self, X, y, sample_weight=None):
            import numpy as np
            if hasattr(y, 'to_tensor'):
                y = y.to_tensor()
            if hasattr(y, 'numpy'):
                y_np = y.detach().cpu().numpy()
            else:
                y_np = np.asarray(y)
            y_pred = self.predict(X)
            from sklearn.metrics import r2_score
            return r2_score(y_np, y_pred, sample_weight=sample_weight)

    class BaseTransformer(BaseEstimator):
        _estimator_type = 'transformer'
        pass

    class BaseClusterer(BaseEstimator):
        _estimator_type = 'clusterer'

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            if self.spec.criterion is None:
                self.spec.criterion = 'mse'

        def fit(self, X, y=None):
            if hasattr(X, 'to_tensor'):
                X = X.to_tensor()
            if y is not None and hasattr(y, 'to_tensor'):
                y = y.to_tensor()
            self._setup_training()
            if y is None:
                y = X
                if self._criterion is None:
                    self._criterion = torch.nn.MSELoss()
            elif self.spec.criterion == 'mse':
                self._criterion = torch.nn.MSELoss()
            else:
                self._criterion = torch.nn.CrossEntropyLoss()
            self._train_loop(X, y)
            return self

        def predict(self, X):
            if hasattr(X, 'to_tensor'):
                X = X.to_tensor()
            self.eval()
            if not isinstance(X, torch.Tensor):
                X = torch.tensor(X, dtype=torch.float32)
            with torch.no_grad():
                model = self._execution_model_container[0]
                preds = model(X)
            return preds.numpy()

    class BaseMetaEstimator(BaseEstimator):
        _estimator_type = 'meta-estimator'
        pass
finally:
    system.watchdog.stop()
    system.exit_sandbox()