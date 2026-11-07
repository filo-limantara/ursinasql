import torch
import torch.nn as nn
import torch.nn.functional as F
from ursina_torch import TrainingSpec, BaseEstimator, BaseClassifier, BaseRegressor, BaseTransformer, BaseClusterer, BaseMetaEstimator
import ursina_torch as pp
import ursina_sql.ops as _ops
import ursina_sql.embeddings as _emb
import ursina_torch.normalizers as _norm
import ursina_torch.defuzzification as _defuz



def safe_cross_entropy(pred, target):
    if pred.ndim == 1 or (pred.ndim == 2 and pred.shape[1] == 1):
        p = pred.view(-1, 1)
        t = target.float().view(-1, 1)
        if (p >= 0.0).all() and (p <= 1.0).all():
            return F.binary_cross_entropy(p.clamp(1e-7, 1.0 - 1e-7), t)
        else:
            return F.binary_cross_entropy_with_logits(p, t)
    t = target.long()
    if t.ndim > 1:
        t = t.squeeze(1)
    return _norm.stable_cross_entropy(pred, t)

def safe_binary_cross_entropy(pred, target):
    p = pred.view(-1, 1) if pred.ndim == 1 else pred
    t = target.float().view_as(p)
    return F.binary_cross_entropy(p.clamp(1e-7, 1.0 - 1e-7), t)

def safe_binary_cross_entropy_with_logits(pred, target):
    p = pred.view(-1, 1) if pred.ndim == 1 else pred
    t = target.float().view_as(p)
    return F.binary_cross_entropy_with_logits(p, t)

def safe_mse_loss(pred, target):
    p = pred.view(-1, 1) if pred.ndim == 1 else pred
    t = target.float().view_as(p) if (isinstance(target, torch.Tensor) and target.dtype != torch.float32) else target.view_as(p)
    return F.mse_loss(p, t)

def my_vector_stack(*args):
    tensors = []
    for x in args:
        if isinstance(x, (list, tuple)): tensors.extend(x) 
        else: tensors.append(x)
    cleaned = []
    for t in tensors:
        if hasattr(t, '_data_tensor'): t = t._data_tensor
        elif hasattr(t, 'values') and hasattr(t.values, 'ndim'): t = t.values
        elif hasattr(t, 'values') and isinstance(t.values, torch.Tensor): t = t.values
        if hasattr(t, 'ndim') and t.ndim == 1: cleaned.append(t.unsqueeze(1))
        else: cleaned.append(t)
    res = torch.cat(cleaned, dim=1)
    return res

def _compute_empirical_prior(init_data, shape, target_col=None):
    import torch
    import numpy as np
    num_classes = shape[0] if len(shape) > 0 else 1
    tgt_tensor = None
    if init_data:
        if target_col and target_col in init_data:
            tgt_tensor = init_data[target_col]
        elif target_col and any(hasattr(v, 'columns') and target_col in v.columns for v in init_data.values()):
            for v in init_data.values():
                if hasattr(v, 'columns') and target_col in v.columns:
                    tgt_tensor = v[target_col]
                    break
        if tgt_tensor is None:
            for candidate in ['df_target', 'target', 'y', 'labels', 'df_y']:
                if candidate in init_data:
                    tgt_tensor = init_data[candidate]
                    break
        if tgt_tensor is None:
            for k, v in init_data.items():
                if k.startswith('_') or k.startswith('p_'): continue
                if hasattr(v, 'columns'):
                    for col_name in ['target', 'label', 'y', 'class', 'dropout']:
                        if col_name in v.columns:
                            tgt_tensor = v[col_name]
                            break
                elif hasattr(v, 'cols'):
                    for col_name in ['target', 'label', 'y', 'class', 'dropout']:
                        if col_name in v.cols:
                            tgt_tensor = v
                            break
                if tgt_tensor is not None:
                    break

    if tgt_tensor is not None:
        y_arr = None
        if hasattr(tgt_tensor, '_data_tensor') and tgt_tensor._data_tensor is not None:
            cols = getattr(tgt_tensor, 'cols', [])
            idx = 0
            for candidate_col in ([target_col] if target_col else ['target', 'label', 'y', 'class', 'dropout']):
                if candidate_col and candidate_col in cols:
                    idx = cols.index(candidate_col)
                    break
            y_arr = tgt_tensor._data_tensor[:, idx]
        elif hasattr(tgt_tensor, 'columns') and hasattr(tgt_tensor, '__getitem__'):
            target_key = target_col if (target_col and target_col in tgt_tensor.columns) else None
            if not target_key:
                for candidate_col in ['target', 'label', 'y', 'class', 'dropout']:
                    if candidate_col in tgt_tensor.columns:
                        target_key = candidate_col
                        break
            if target_key:
                y_arr = tgt_tensor[target_key].values
            elif len(tgt_tensor.columns) == 1:
                y_arr = tgt_tensor.iloc[:, 0].values
        elif hasattr(tgt_tensor, 'values') and not callable(tgt_tensor.values):
            y_arr = tgt_tensor.values
        elif hasattr(tgt_tensor, 'to_tensor') and callable(tgt_tensor.to_tensor):
            y_arr = tgt_tensor.to_tensor()
        else:
            y_arr = tgt_tensor

        if hasattr(y_arr, 'to_numpy'):
            y_arr = y_arr.to_numpy()
        elif isinstance(y_arr, torch.Tensor):
            y_arr = y_arr.detach().cpu().numpy()
        elif not isinstance(y_arr, np.ndarray):
            y_arr = np.asarray(y_arr)

        y_arr = y_arr.squeeze()
        if y_arr.ndim == 1 and len(y_arr) > 0:
            y_clean = y_arr[~np.isnan(y_arr)].astype(int)
            total = len(y_clean)
            if total > 0:
                if num_classes > 1:
                    counts = np.bincount(y_clean, minlength=num_classes)[:num_classes].astype(float)
                    probs = (counts + 1.0) / (total + num_classes)
                    log_probs = np.log(probs)
                    prior = log_probs - np.mean(log_probs)
                    return torch.tensor(prior, dtype=torch.float32)
                else:
                    pos_count = np.sum(y_clean == 1)
                    p = (pos_count + 1.0) / (total + 2.0)
                    logit = np.log(p / (1.0 - p))
                    return torch.tensor([logit], dtype=torch.float32)
    return torch.zeros(shape, dtype=torch.float32)


class GeneratedModel(BaseRegressor, nn.Module):
    def __init__(self, training_spec=None, init_data=None, **kwargs):
        if init_data is None: init_data = {}
        pass
        nn.Module.__init__(self)
        # Initialize mixins if present
        for base in GeneratedModel.__bases__:
            if base.__name__ != 'Module':
                base.__init__(self, training_spec=training_spec, **kwargs)
        val_df_0 = init_data['df_0']
        if hasattr(val_df_0, "to_tensor") and callable(val_df_0.to_tensor):
            val_df_0 = val_df_0.to_tensor()
        elif hasattr(val_df_0, "values") and not callable(val_df_0.values):
            val_df_0 = val_df_0.values
        if isinstance(val_df_0, nn.Parameter):
            self.p_df_0 = val_df_0
        else:
            if not isinstance(val_df_0, torch.Tensor):
                val_df_0 = torch.tensor(val_df_0, dtype=torch.float32)
            self.p_df_0 = nn.Parameter(val_df_0, requires_grad=False)
        self.p_df_0.requires_grad = False
        self.apply(self._init_weights)

    def forward(self, x=None, *args, **kwargs):
        # FORWARD KWARGS KEYS print statement removed for TorchDynamo compatibility
        # result = solid_init_func(cls, *args, **kwargs)
        df_0 = kwargs.get("None", self.p_df_0)
        df_1 = (df_0 if df_0.ndim > 1 else df_0.view(-1, 1))[:, 0:1]
        df_2 = torch.squeeze(df_1, 1)
        df_3 = (df_0 if df_0.ndim > 1 else df_0.view(-1, 1))[:, 1:2]
        df_4 = torch.squeeze(df_3, 1)
        _tensors_df_5 = [(x if x.ndim > 1 else x.view(-1, 1)) for x in [df_2, df_4]]
        _max_size_df_5 = max(x.size(0) for x in _tensors_df_5)
        _tensors_df_5 = [x.expand(_max_size_df_5, -1) if x.size(0) == 1 else x for x in _tensors_df_5]
        df_5 = torch.cat(_tensors_df_5, dim=1)
        return df_5

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)