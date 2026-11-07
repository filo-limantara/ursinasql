import torch
import torch.nn as nn
import torch.nn.functional as F
from ursina_torch import TrainingSpec, BaseEstimator, BaseClassifier, BaseRegressor, BaseTransformer, BaseClusterer, BaseMetaEstimator
import ursina_torch as pp
import ursina_sql.ops as _ops
import ursina_sql.embeddings as _emb
import ursina_torch.normalizers as _norm
import ursina_torch.defuzzification as _defuz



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


class Model(BaseRegressor, nn.Module):
    def __init__(self, training_spec=None, init_data=None, **kwargs):
        if init_data is None: init_data = {}
        pass
        nn.Module.__init__(self)
        # Initialize mixins if present
        for base in Model.__bases__:
            if base.__name__ != 'Module':
                base.__init__(self, training_spec=training_spec, **kwargs)
        val_df_0 = init_data['df_0']
        if hasattr(val_df_0, "_data_tensor") and val_df_0._data_tensor is not None:
            val_df_0 = val_df_0._data_tensor
        elif hasattr(val_df_0, "values") and not callable(val_df_0.values):
            val_df_0 = val_df_0.values
        if isinstance(val_df_0, nn.Parameter):
            self.p_df_0 = val_df_0
        else:
            if not isinstance(val_df_0, torch.Tensor):
                val_df_0 = torch.tensor(val_df_0, dtype=torch.float32)
            self.p_df_0 = nn.Parameter(val_df_0, requires_grad=True)
        self.p_df_0.requires_grad = True
        val_c9edf4d67bca4a10a7a32fb31ad76e07 = init_data.get("c9edf4d67bca4a10a7a32fb31ad76e07")
        if val_c9edf4d67bca4a10a7a32fb31ad76e07 is not None:
            if hasattr(val_c9edf4d67bca4a10a7a32fb31ad76e07, "_data_tensor") and val_c9edf4d67bca4a10a7a32fb31ad76e07._data_tensor is not None:
                val_c9edf4d67bca4a10a7a32fb31ad76e07 = val_c9edf4d67bca4a10a7a32fb31ad76e07._data_tensor
            elif hasattr(val_c9edf4d67bca4a10a7a32fb31ad76e07, "values") and not callable(val_c9edf4d67bca4a10a7a32fb31ad76e07.values):
                val_c9edf4d67bca4a10a7a32fb31ad76e07 = val_c9edf4d67bca4a10a7a32fb31ad76e07.values
            if isinstance(val_c9edf4d67bca4a10a7a32fb31ad76e07, nn.Parameter):
                self.p_c9edf4d67bca4a10a7a32fb31ad76e07 = val_c9edf4d67bca4a10a7a32fb31ad76e07
            else:
                if not isinstance(val_c9edf4d67bca4a10a7a32fb31ad76e07, torch.Tensor):
                    val_c9edf4d67bca4a10a7a32fb31ad76e07 = torch.tensor(val_c9edf4d67bca4a10a7a32fb31ad76e07, dtype=torch.float32)
                self.p_c9edf4d67bca4a10a7a32fb31ad76e07 = nn.Parameter(val_c9edf4d67bca4a10a7a32fb31ad76e07, requires_grad=True)
        val_f13008955dcc443386567b5089343b78 = init_data.get("f13008955dcc443386567b5089343b78")
        if val_f13008955dcc443386567b5089343b78 is not None:
            if hasattr(val_f13008955dcc443386567b5089343b78, "_data_tensor") and val_f13008955dcc443386567b5089343b78._data_tensor is not None:
                val_f13008955dcc443386567b5089343b78 = val_f13008955dcc443386567b5089343b78._data_tensor
            elif hasattr(val_f13008955dcc443386567b5089343b78, "values") and not callable(val_f13008955dcc443386567b5089343b78.values):
                val_f13008955dcc443386567b5089343b78 = val_f13008955dcc443386567b5089343b78.values
            if isinstance(val_f13008955dcc443386567b5089343b78, nn.Parameter):
                self.p_f13008955dcc443386567b5089343b78 = val_f13008955dcc443386567b5089343b78
            else:
                if not isinstance(val_f13008955dcc443386567b5089343b78, torch.Tensor):
                    val_f13008955dcc443386567b5089343b78 = torch.tensor(val_f13008955dcc443386567b5089343b78, dtype=torch.float32)
                self.p_f13008955dcc443386567b5089343b78 = nn.Parameter(val_f13008955dcc443386567b5089343b78, requires_grad=True)
        val__23adb71384b94c15a8d7acaf070eabea = init_data.get("_23adb71384b94c15a8d7acaf070eabea")
        if val__23adb71384b94c15a8d7acaf070eabea is not None:
            if hasattr(val__23adb71384b94c15a8d7acaf070eabea, "_data_tensor") and val__23adb71384b94c15a8d7acaf070eabea._data_tensor is not None:
                val__23adb71384b94c15a8d7acaf070eabea = val__23adb71384b94c15a8d7acaf070eabea._data_tensor
            elif hasattr(val__23adb71384b94c15a8d7acaf070eabea, "values") and not callable(val__23adb71384b94c15a8d7acaf070eabea.values):
                val__23adb71384b94c15a8d7acaf070eabea = val__23adb71384b94c15a8d7acaf070eabea.values
            if isinstance(val__23adb71384b94c15a8d7acaf070eabea, nn.Parameter):
                self.p__23adb71384b94c15a8d7acaf070eabea = val__23adb71384b94c15a8d7acaf070eabea
            else:
                if not isinstance(val__23adb71384b94c15a8d7acaf070eabea, torch.Tensor):
                    val__23adb71384b94c15a8d7acaf070eabea = torch.tensor(val__23adb71384b94c15a8d7acaf070eabea, dtype=torch.float32)
                self.p__23adb71384b94c15a8d7acaf070eabea = nn.Parameter(val__23adb71384b94c15a8d7acaf070eabea, requires_grad=True)
        val__04c4f965dc9148fa89c251d92b404244 = init_data.get("_04c4f965dc9148fa89c251d92b404244")
        if val__04c4f965dc9148fa89c251d92b404244 is not None:
            if hasattr(val__04c4f965dc9148fa89c251d92b404244, "_data_tensor") and val__04c4f965dc9148fa89c251d92b404244._data_tensor is not None:
                val__04c4f965dc9148fa89c251d92b404244 = val__04c4f965dc9148fa89c251d92b404244._data_tensor
            elif hasattr(val__04c4f965dc9148fa89c251d92b404244, "values") and not callable(val__04c4f965dc9148fa89c251d92b404244.values):
                val__04c4f965dc9148fa89c251d92b404244 = val__04c4f965dc9148fa89c251d92b404244.values
            if isinstance(val__04c4f965dc9148fa89c251d92b404244, nn.Parameter):
                self.p__04c4f965dc9148fa89c251d92b404244 = val__04c4f965dc9148fa89c251d92b404244
            else:
                if not isinstance(val__04c4f965dc9148fa89c251d92b404244, torch.Tensor):
                    val__04c4f965dc9148fa89c251d92b404244 = torch.tensor(val__04c4f965dc9148fa89c251d92b404244, dtype=torch.float32)
                self.p__04c4f965dc9148fa89c251d92b404244 = nn.Parameter(val__04c4f965dc9148fa89c251d92b404244, requires_grad=True)
        val__1ba0e447227a418a92c6c13e1370b5f3 = init_data.get("_1ba0e447227a418a92c6c13e1370b5f3")
        if val__1ba0e447227a418a92c6c13e1370b5f3 is not None:
            if hasattr(val__1ba0e447227a418a92c6c13e1370b5f3, "_data_tensor") and val__1ba0e447227a418a92c6c13e1370b5f3._data_tensor is not None:
                val__1ba0e447227a418a92c6c13e1370b5f3 = val__1ba0e447227a418a92c6c13e1370b5f3._data_tensor
            elif hasattr(val__1ba0e447227a418a92c6c13e1370b5f3, "values") and not callable(val__1ba0e447227a418a92c6c13e1370b5f3.values):
                val__1ba0e447227a418a92c6c13e1370b5f3 = val__1ba0e447227a418a92c6c13e1370b5f3.values
            if isinstance(val__1ba0e447227a418a92c6c13e1370b5f3, nn.Parameter):
                self.p__1ba0e447227a418a92c6c13e1370b5f3 = val__1ba0e447227a418a92c6c13e1370b5f3
            else:
                if not isinstance(val__1ba0e447227a418a92c6c13e1370b5f3, torch.Tensor):
                    val__1ba0e447227a418a92c6c13e1370b5f3 = torch.tensor(val__1ba0e447227a418a92c6c13e1370b5f3, dtype=torch.float32)
                self.p__1ba0e447227a418a92c6c13e1370b5f3 = nn.Parameter(val__1ba0e447227a418a92c6c13e1370b5f3, requires_grad=True)
        val__203eed345f654b7b82f1e22dff7ff3dd = init_data.get("_203eed345f654b7b82f1e22dff7ff3dd")
        if val__203eed345f654b7b82f1e22dff7ff3dd is not None:
            if hasattr(val__203eed345f654b7b82f1e22dff7ff3dd, "_data_tensor") and val__203eed345f654b7b82f1e22dff7ff3dd._data_tensor is not None:
                val__203eed345f654b7b82f1e22dff7ff3dd = val__203eed345f654b7b82f1e22dff7ff3dd._data_tensor
            elif hasattr(val__203eed345f654b7b82f1e22dff7ff3dd, "values") and not callable(val__203eed345f654b7b82f1e22dff7ff3dd.values):
                val__203eed345f654b7b82f1e22dff7ff3dd = val__203eed345f654b7b82f1e22dff7ff3dd.values
            if isinstance(val__203eed345f654b7b82f1e22dff7ff3dd, nn.Parameter):
                self.p__203eed345f654b7b82f1e22dff7ff3dd = val__203eed345f654b7b82f1e22dff7ff3dd
            else:
                if not isinstance(val__203eed345f654b7b82f1e22dff7ff3dd, torch.Tensor):
                    val__203eed345f654b7b82f1e22dff7ff3dd = torch.tensor(val__203eed345f654b7b82f1e22dff7ff3dd, dtype=torch.float32)
                self.p__203eed345f654b7b82f1e22dff7ff3dd = nn.Parameter(val__203eed345f654b7b82f1e22dff7ff3dd, requires_grad=True)
        val_f81a02e296134dc2a94dc1e0837de19a = init_data.get("f81a02e296134dc2a94dc1e0837de19a")
        if val_f81a02e296134dc2a94dc1e0837de19a is not None:
            if hasattr(val_f81a02e296134dc2a94dc1e0837de19a, "_data_tensor") and val_f81a02e296134dc2a94dc1e0837de19a._data_tensor is not None:
                val_f81a02e296134dc2a94dc1e0837de19a = val_f81a02e296134dc2a94dc1e0837de19a._data_tensor
            elif hasattr(val_f81a02e296134dc2a94dc1e0837de19a, "values") and not callable(val_f81a02e296134dc2a94dc1e0837de19a.values):
                val_f81a02e296134dc2a94dc1e0837de19a = val_f81a02e296134dc2a94dc1e0837de19a.values
            if isinstance(val_f81a02e296134dc2a94dc1e0837de19a, nn.Parameter):
                self.p_f81a02e296134dc2a94dc1e0837de19a = val_f81a02e296134dc2a94dc1e0837de19a
            else:
                if not isinstance(val_f81a02e296134dc2a94dc1e0837de19a, torch.Tensor):
                    val_f81a02e296134dc2a94dc1e0837de19a = torch.tensor(val_f81a02e296134dc2a94dc1e0837de19a, dtype=torch.float32)
                self.p_f81a02e296134dc2a94dc1e0837de19a = nn.Parameter(val_f81a02e296134dc2a94dc1e0837de19a, requires_grad=True)
        val__6f8737432f4f4f54add1ef86ec68db1a = init_data.get("_6f8737432f4f4f54add1ef86ec68db1a")
        if val__6f8737432f4f4f54add1ef86ec68db1a is not None:
            if hasattr(val__6f8737432f4f4f54add1ef86ec68db1a, "_data_tensor") and val__6f8737432f4f4f54add1ef86ec68db1a._data_tensor is not None:
                val__6f8737432f4f4f54add1ef86ec68db1a = val__6f8737432f4f4f54add1ef86ec68db1a._data_tensor
            elif hasattr(val__6f8737432f4f4f54add1ef86ec68db1a, "values") and not callable(val__6f8737432f4f4f54add1ef86ec68db1a.values):
                val__6f8737432f4f4f54add1ef86ec68db1a = val__6f8737432f4f4f54add1ef86ec68db1a.values
            if isinstance(val__6f8737432f4f4f54add1ef86ec68db1a, nn.Parameter):
                self.p__6f8737432f4f4f54add1ef86ec68db1a = val__6f8737432f4f4f54add1ef86ec68db1a
            else:
                if not isinstance(val__6f8737432f4f4f54add1ef86ec68db1a, torch.Tensor):
                    val__6f8737432f4f4f54add1ef86ec68db1a = torch.tensor(val__6f8737432f4f4f54add1ef86ec68db1a, dtype=torch.float32)
                self.p__6f8737432f4f4f54add1ef86ec68db1a = nn.Parameter(val__6f8737432f4f4f54add1ef86ec68db1a, requires_grad=True)
        val__7f75e68e7c57404f9fcb131e1f431b0e = init_data.get("_7f75e68e7c57404f9fcb131e1f431b0e")
        if val__7f75e68e7c57404f9fcb131e1f431b0e is not None:
            if hasattr(val__7f75e68e7c57404f9fcb131e1f431b0e, "_data_tensor") and val__7f75e68e7c57404f9fcb131e1f431b0e._data_tensor is not None:
                val__7f75e68e7c57404f9fcb131e1f431b0e = val__7f75e68e7c57404f9fcb131e1f431b0e._data_tensor
            elif hasattr(val__7f75e68e7c57404f9fcb131e1f431b0e, "values") and not callable(val__7f75e68e7c57404f9fcb131e1f431b0e.values):
                val__7f75e68e7c57404f9fcb131e1f431b0e = val__7f75e68e7c57404f9fcb131e1f431b0e.values
            if isinstance(val__7f75e68e7c57404f9fcb131e1f431b0e, nn.Parameter):
                self.p__7f75e68e7c57404f9fcb131e1f431b0e = val__7f75e68e7c57404f9fcb131e1f431b0e
            else:
                if not isinstance(val__7f75e68e7c57404f9fcb131e1f431b0e, torch.Tensor):
                    val__7f75e68e7c57404f9fcb131e1f431b0e = torch.tensor(val__7f75e68e7c57404f9fcb131e1f431b0e, dtype=torch.float32)
                self.p__7f75e68e7c57404f9fcb131e1f431b0e = nn.Parameter(val__7f75e68e7c57404f9fcb131e1f431b0e, requires_grad=True)
        val_f3986d3f50b548bea045ea989b57a734 = init_data.get("f3986d3f50b548bea045ea989b57a734")
        if val_f3986d3f50b548bea045ea989b57a734 is not None:
            if hasattr(val_f3986d3f50b548bea045ea989b57a734, "_data_tensor") and val_f3986d3f50b548bea045ea989b57a734._data_tensor is not None:
                val_f3986d3f50b548bea045ea989b57a734 = val_f3986d3f50b548bea045ea989b57a734._data_tensor
            elif hasattr(val_f3986d3f50b548bea045ea989b57a734, "values") and not callable(val_f3986d3f50b548bea045ea989b57a734.values):
                val_f3986d3f50b548bea045ea989b57a734 = val_f3986d3f50b548bea045ea989b57a734.values
            if isinstance(val_f3986d3f50b548bea045ea989b57a734, nn.Parameter):
                self.p_f3986d3f50b548bea045ea989b57a734 = val_f3986d3f50b548bea045ea989b57a734
            else:
                if not isinstance(val_f3986d3f50b548bea045ea989b57a734, torch.Tensor):
                    val_f3986d3f50b548bea045ea989b57a734 = torch.tensor(val_f3986d3f50b548bea045ea989b57a734, dtype=torch.float32)
                self.p_f3986d3f50b548bea045ea989b57a734 = nn.Parameter(val_f3986d3f50b548bea045ea989b57a734, requires_grad=True)
        val_ff7a1b81f12645eeb142746baedf5140 = init_data.get("ff7a1b81f12645eeb142746baedf5140")
        if val_ff7a1b81f12645eeb142746baedf5140 is not None:
            if hasattr(val_ff7a1b81f12645eeb142746baedf5140, "_data_tensor") and val_ff7a1b81f12645eeb142746baedf5140._data_tensor is not None:
                val_ff7a1b81f12645eeb142746baedf5140 = val_ff7a1b81f12645eeb142746baedf5140._data_tensor
            elif hasattr(val_ff7a1b81f12645eeb142746baedf5140, "values") and not callable(val_ff7a1b81f12645eeb142746baedf5140.values):
                val_ff7a1b81f12645eeb142746baedf5140 = val_ff7a1b81f12645eeb142746baedf5140.values
            if isinstance(val_ff7a1b81f12645eeb142746baedf5140, nn.Parameter):
                self.p_ff7a1b81f12645eeb142746baedf5140 = val_ff7a1b81f12645eeb142746baedf5140
            else:
                if not isinstance(val_ff7a1b81f12645eeb142746baedf5140, torch.Tensor):
                    val_ff7a1b81f12645eeb142746baedf5140 = torch.tensor(val_ff7a1b81f12645eeb142746baedf5140, dtype=torch.float32)
                self.p_ff7a1b81f12645eeb142746baedf5140 = nn.Parameter(val_ff7a1b81f12645eeb142746baedf5140, requires_grad=True)
        val__523397c8c95b4f16a2bd481643c6c11c = init_data.get("_523397c8c95b4f16a2bd481643c6c11c")
        if val__523397c8c95b4f16a2bd481643c6c11c is not None:
            if hasattr(val__523397c8c95b4f16a2bd481643c6c11c, "_data_tensor") and val__523397c8c95b4f16a2bd481643c6c11c._data_tensor is not None:
                val__523397c8c95b4f16a2bd481643c6c11c = val__523397c8c95b4f16a2bd481643c6c11c._data_tensor
            elif hasattr(val__523397c8c95b4f16a2bd481643c6c11c, "values") and not callable(val__523397c8c95b4f16a2bd481643c6c11c.values):
                val__523397c8c95b4f16a2bd481643c6c11c = val__523397c8c95b4f16a2bd481643c6c11c.values
            if isinstance(val__523397c8c95b4f16a2bd481643c6c11c, nn.Parameter):
                self.p__523397c8c95b4f16a2bd481643c6c11c = val__523397c8c95b4f16a2bd481643c6c11c
            else:
                if not isinstance(val__523397c8c95b4f16a2bd481643c6c11c, torch.Tensor):
                    val__523397c8c95b4f16a2bd481643c6c11c = torch.tensor(val__523397c8c95b4f16a2bd481643c6c11c, dtype=torch.float32)
                self.p__523397c8c95b4f16a2bd481643c6c11c = nn.Parameter(val__523397c8c95b4f16a2bd481643c6c11c, requires_grad=True)
        val__93bd6d73ec5e4a72b8dcc7efa37507f5 = init_data.get("_93bd6d73ec5e4a72b8dcc7efa37507f5")
        if val__93bd6d73ec5e4a72b8dcc7efa37507f5 is not None:
            if hasattr(val__93bd6d73ec5e4a72b8dcc7efa37507f5, "_data_tensor") and val__93bd6d73ec5e4a72b8dcc7efa37507f5._data_tensor is not None:
                val__93bd6d73ec5e4a72b8dcc7efa37507f5 = val__93bd6d73ec5e4a72b8dcc7efa37507f5._data_tensor
            elif hasattr(val__93bd6d73ec5e4a72b8dcc7efa37507f5, "values") and not callable(val__93bd6d73ec5e4a72b8dcc7efa37507f5.values):
                val__93bd6d73ec5e4a72b8dcc7efa37507f5 = val__93bd6d73ec5e4a72b8dcc7efa37507f5.values
            if isinstance(val__93bd6d73ec5e4a72b8dcc7efa37507f5, nn.Parameter):
                self.p__93bd6d73ec5e4a72b8dcc7efa37507f5 = val__93bd6d73ec5e4a72b8dcc7efa37507f5
            else:
                if not isinstance(val__93bd6d73ec5e4a72b8dcc7efa37507f5, torch.Tensor):
                    val__93bd6d73ec5e4a72b8dcc7efa37507f5 = torch.tensor(val__93bd6d73ec5e4a72b8dcc7efa37507f5, dtype=torch.float32)
                self.p__93bd6d73ec5e4a72b8dcc7efa37507f5 = nn.Parameter(val__93bd6d73ec5e4a72b8dcc7efa37507f5, requires_grad=True)
        val__22d67c4f520246da970ead92761f3928 = init_data.get("_22d67c4f520246da970ead92761f3928")
        if val__22d67c4f520246da970ead92761f3928 is not None:
            if hasattr(val__22d67c4f520246da970ead92761f3928, "_data_tensor") and val__22d67c4f520246da970ead92761f3928._data_tensor is not None:
                val__22d67c4f520246da970ead92761f3928 = val__22d67c4f520246da970ead92761f3928._data_tensor
            elif hasattr(val__22d67c4f520246da970ead92761f3928, "values") and not callable(val__22d67c4f520246da970ead92761f3928.values):
                val__22d67c4f520246da970ead92761f3928 = val__22d67c4f520246da970ead92761f3928.values
            if isinstance(val__22d67c4f520246da970ead92761f3928, nn.Parameter):
                self.p__22d67c4f520246da970ead92761f3928 = val__22d67c4f520246da970ead92761f3928
            else:
                if not isinstance(val__22d67c4f520246da970ead92761f3928, torch.Tensor):
                    val__22d67c4f520246da970ead92761f3928 = torch.tensor(val__22d67c4f520246da970ead92761f3928, dtype=torch.float32)
                self.p__22d67c4f520246da970ead92761f3928 = nn.Parameter(val__22d67c4f520246da970ead92761f3928, requires_grad=True)
        val__4cfc3cdeef894b13917d364e58d97484 = init_data.get("_4cfc3cdeef894b13917d364e58d97484")
        if val__4cfc3cdeef894b13917d364e58d97484 is not None:
            if hasattr(val__4cfc3cdeef894b13917d364e58d97484, "_data_tensor") and val__4cfc3cdeef894b13917d364e58d97484._data_tensor is not None:
                val__4cfc3cdeef894b13917d364e58d97484 = val__4cfc3cdeef894b13917d364e58d97484._data_tensor
            elif hasattr(val__4cfc3cdeef894b13917d364e58d97484, "values") and not callable(val__4cfc3cdeef894b13917d364e58d97484.values):
                val__4cfc3cdeef894b13917d364e58d97484 = val__4cfc3cdeef894b13917d364e58d97484.values
            if isinstance(val__4cfc3cdeef894b13917d364e58d97484, nn.Parameter):
                self.p__4cfc3cdeef894b13917d364e58d97484 = val__4cfc3cdeef894b13917d364e58d97484
            else:
                if not isinstance(val__4cfc3cdeef894b13917d364e58d97484, torch.Tensor):
                    val__4cfc3cdeef894b13917d364e58d97484 = torch.tensor(val__4cfc3cdeef894b13917d364e58d97484, dtype=torch.float32)
                self.p__4cfc3cdeef894b13917d364e58d97484 = nn.Parameter(val__4cfc3cdeef894b13917d364e58d97484, requires_grad=True)
        val_a7991bcb775342a8b9cca40a92906eaf = init_data.get("a7991bcb775342a8b9cca40a92906eaf")
        if val_a7991bcb775342a8b9cca40a92906eaf is not None:
            if hasattr(val_a7991bcb775342a8b9cca40a92906eaf, "_data_tensor") and val_a7991bcb775342a8b9cca40a92906eaf._data_tensor is not None:
                val_a7991bcb775342a8b9cca40a92906eaf = val_a7991bcb775342a8b9cca40a92906eaf._data_tensor
            elif hasattr(val_a7991bcb775342a8b9cca40a92906eaf, "values") and not callable(val_a7991bcb775342a8b9cca40a92906eaf.values):
                val_a7991bcb775342a8b9cca40a92906eaf = val_a7991bcb775342a8b9cca40a92906eaf.values
            if isinstance(val_a7991bcb775342a8b9cca40a92906eaf, nn.Parameter):
                self.p_a7991bcb775342a8b9cca40a92906eaf = val_a7991bcb775342a8b9cca40a92906eaf
            else:
                if not isinstance(val_a7991bcb775342a8b9cca40a92906eaf, torch.Tensor):
                    val_a7991bcb775342a8b9cca40a92906eaf = torch.tensor(val_a7991bcb775342a8b9cca40a92906eaf, dtype=torch.float32)
                self.p_a7991bcb775342a8b9cca40a92906eaf = nn.Parameter(val_a7991bcb775342a8b9cca40a92906eaf, requires_grad=True)
        val__965ad0bfe3454cfdbbaf992ca10ee8b5 = init_data.get("_965ad0bfe3454cfdbbaf992ca10ee8b5")
        if val__965ad0bfe3454cfdbbaf992ca10ee8b5 is not None:
            if hasattr(val__965ad0bfe3454cfdbbaf992ca10ee8b5, "_data_tensor") and val__965ad0bfe3454cfdbbaf992ca10ee8b5._data_tensor is not None:
                val__965ad0bfe3454cfdbbaf992ca10ee8b5 = val__965ad0bfe3454cfdbbaf992ca10ee8b5._data_tensor
            elif hasattr(val__965ad0bfe3454cfdbbaf992ca10ee8b5, "values") and not callable(val__965ad0bfe3454cfdbbaf992ca10ee8b5.values):
                val__965ad0bfe3454cfdbbaf992ca10ee8b5 = val__965ad0bfe3454cfdbbaf992ca10ee8b5.values
            if isinstance(val__965ad0bfe3454cfdbbaf992ca10ee8b5, nn.Parameter):
                self.p__965ad0bfe3454cfdbbaf992ca10ee8b5 = val__965ad0bfe3454cfdbbaf992ca10ee8b5
            else:
                if not isinstance(val__965ad0bfe3454cfdbbaf992ca10ee8b5, torch.Tensor):
                    val__965ad0bfe3454cfdbbaf992ca10ee8b5 = torch.tensor(val__965ad0bfe3454cfdbbaf992ca10ee8b5, dtype=torch.float32)
                self.p__965ad0bfe3454cfdbbaf992ca10ee8b5 = nn.Parameter(val__965ad0bfe3454cfdbbaf992ca10ee8b5, requires_grad=True)
        val_fb5070e9bb7a410da93574d4cb9eb534 = init_data.get("fb5070e9bb7a410da93574d4cb9eb534")
        if val_fb5070e9bb7a410da93574d4cb9eb534 is not None:
            if hasattr(val_fb5070e9bb7a410da93574d4cb9eb534, "_data_tensor") and val_fb5070e9bb7a410da93574d4cb9eb534._data_tensor is not None:
                val_fb5070e9bb7a410da93574d4cb9eb534 = val_fb5070e9bb7a410da93574d4cb9eb534._data_tensor
            elif hasattr(val_fb5070e9bb7a410da93574d4cb9eb534, "values") and not callable(val_fb5070e9bb7a410da93574d4cb9eb534.values):
                val_fb5070e9bb7a410da93574d4cb9eb534 = val_fb5070e9bb7a410da93574d4cb9eb534.values
            if isinstance(val_fb5070e9bb7a410da93574d4cb9eb534, nn.Parameter):
                self.p_fb5070e9bb7a410da93574d4cb9eb534 = val_fb5070e9bb7a410da93574d4cb9eb534
            else:
                if not isinstance(val_fb5070e9bb7a410da93574d4cb9eb534, torch.Tensor):
                    val_fb5070e9bb7a410da93574d4cb9eb534 = torch.tensor(val_fb5070e9bb7a410da93574d4cb9eb534, dtype=torch.float32)
                self.p_fb5070e9bb7a410da93574d4cb9eb534 = nn.Parameter(val_fb5070e9bb7a410da93574d4cb9eb534, requires_grad=True)
        val__3d9bf615fe9640e7b9c47b3f10643c35 = init_data.get("_3d9bf615fe9640e7b9c47b3f10643c35")
        if val__3d9bf615fe9640e7b9c47b3f10643c35 is not None:
            if hasattr(val__3d9bf615fe9640e7b9c47b3f10643c35, "_data_tensor") and val__3d9bf615fe9640e7b9c47b3f10643c35._data_tensor is not None:
                val__3d9bf615fe9640e7b9c47b3f10643c35 = val__3d9bf615fe9640e7b9c47b3f10643c35._data_tensor
            elif hasattr(val__3d9bf615fe9640e7b9c47b3f10643c35, "values") and not callable(val__3d9bf615fe9640e7b9c47b3f10643c35.values):
                val__3d9bf615fe9640e7b9c47b3f10643c35 = val__3d9bf615fe9640e7b9c47b3f10643c35.values
            if isinstance(val__3d9bf615fe9640e7b9c47b3f10643c35, nn.Parameter):
                self.p__3d9bf615fe9640e7b9c47b3f10643c35 = val__3d9bf615fe9640e7b9c47b3f10643c35
            else:
                if not isinstance(val__3d9bf615fe9640e7b9c47b3f10643c35, torch.Tensor):
                    val__3d9bf615fe9640e7b9c47b3f10643c35 = torch.tensor(val__3d9bf615fe9640e7b9c47b3f10643c35, dtype=torch.float32)
                self.p__3d9bf615fe9640e7b9c47b3f10643c35 = nn.Parameter(val__3d9bf615fe9640e7b9c47b3f10643c35, requires_grad=True)
        val_d9fce7cb7e8b4e56a443dead2fbb07f0 = init_data.get("d9fce7cb7e8b4e56a443dead2fbb07f0")
        if val_d9fce7cb7e8b4e56a443dead2fbb07f0 is not None:
            if hasattr(val_d9fce7cb7e8b4e56a443dead2fbb07f0, "_data_tensor") and val_d9fce7cb7e8b4e56a443dead2fbb07f0._data_tensor is not None:
                val_d9fce7cb7e8b4e56a443dead2fbb07f0 = val_d9fce7cb7e8b4e56a443dead2fbb07f0._data_tensor
            elif hasattr(val_d9fce7cb7e8b4e56a443dead2fbb07f0, "values") and not callable(val_d9fce7cb7e8b4e56a443dead2fbb07f0.values):
                val_d9fce7cb7e8b4e56a443dead2fbb07f0 = val_d9fce7cb7e8b4e56a443dead2fbb07f0.values
            if isinstance(val_d9fce7cb7e8b4e56a443dead2fbb07f0, nn.Parameter):
                self.p_d9fce7cb7e8b4e56a443dead2fbb07f0 = val_d9fce7cb7e8b4e56a443dead2fbb07f0
            else:
                if not isinstance(val_d9fce7cb7e8b4e56a443dead2fbb07f0, torch.Tensor):
                    val_d9fce7cb7e8b4e56a443dead2fbb07f0 = torch.tensor(val_d9fce7cb7e8b4e56a443dead2fbb07f0, dtype=torch.float32)
                self.p_d9fce7cb7e8b4e56a443dead2fbb07f0 = nn.Parameter(val_d9fce7cb7e8b4e56a443dead2fbb07f0, requires_grad=True)
        val__332c21b6b07e45528ee296bc42418f3d = init_data.get("_332c21b6b07e45528ee296bc42418f3d")
        if val__332c21b6b07e45528ee296bc42418f3d is not None:
            if hasattr(val__332c21b6b07e45528ee296bc42418f3d, "_data_tensor") and val__332c21b6b07e45528ee296bc42418f3d._data_tensor is not None:
                val__332c21b6b07e45528ee296bc42418f3d = val__332c21b6b07e45528ee296bc42418f3d._data_tensor
            elif hasattr(val__332c21b6b07e45528ee296bc42418f3d, "values") and not callable(val__332c21b6b07e45528ee296bc42418f3d.values):
                val__332c21b6b07e45528ee296bc42418f3d = val__332c21b6b07e45528ee296bc42418f3d.values
            if isinstance(val__332c21b6b07e45528ee296bc42418f3d, nn.Parameter):
                self.p__332c21b6b07e45528ee296bc42418f3d = val__332c21b6b07e45528ee296bc42418f3d
            else:
                if not isinstance(val__332c21b6b07e45528ee296bc42418f3d, torch.Tensor):
                    val__332c21b6b07e45528ee296bc42418f3d = torch.tensor(val__332c21b6b07e45528ee296bc42418f3d, dtype=torch.float32)
                self.p__332c21b6b07e45528ee296bc42418f3d = nn.Parameter(val__332c21b6b07e45528ee296bc42418f3d, requires_grad=True)
        val_aa79f8d099d4447cb0e7a3113b271fa6 = init_data.get("aa79f8d099d4447cb0e7a3113b271fa6")
        if val_aa79f8d099d4447cb0e7a3113b271fa6 is not None:
            if hasattr(val_aa79f8d099d4447cb0e7a3113b271fa6, "_data_tensor") and val_aa79f8d099d4447cb0e7a3113b271fa6._data_tensor is not None:
                val_aa79f8d099d4447cb0e7a3113b271fa6 = val_aa79f8d099d4447cb0e7a3113b271fa6._data_tensor
            elif hasattr(val_aa79f8d099d4447cb0e7a3113b271fa6, "values") and not callable(val_aa79f8d099d4447cb0e7a3113b271fa6.values):
                val_aa79f8d099d4447cb0e7a3113b271fa6 = val_aa79f8d099d4447cb0e7a3113b271fa6.values
            if isinstance(val_aa79f8d099d4447cb0e7a3113b271fa6, nn.Parameter):
                self.p_aa79f8d099d4447cb0e7a3113b271fa6 = val_aa79f8d099d4447cb0e7a3113b271fa6
            else:
                if not isinstance(val_aa79f8d099d4447cb0e7a3113b271fa6, torch.Tensor):
                    val_aa79f8d099d4447cb0e7a3113b271fa6 = torch.tensor(val_aa79f8d099d4447cb0e7a3113b271fa6, dtype=torch.float32)
                self.p_aa79f8d099d4447cb0e7a3113b271fa6 = nn.Parameter(val_aa79f8d099d4447cb0e7a3113b271fa6, requires_grad=True)
        val__6be7ce35d9e1470c9eb3bdd48c3531df = init_data.get("_6be7ce35d9e1470c9eb3bdd48c3531df")
        if val__6be7ce35d9e1470c9eb3bdd48c3531df is not None:
            if hasattr(val__6be7ce35d9e1470c9eb3bdd48c3531df, "_data_tensor") and val__6be7ce35d9e1470c9eb3bdd48c3531df._data_tensor is not None:
                val__6be7ce35d9e1470c9eb3bdd48c3531df = val__6be7ce35d9e1470c9eb3bdd48c3531df._data_tensor
            elif hasattr(val__6be7ce35d9e1470c9eb3bdd48c3531df, "values") and not callable(val__6be7ce35d9e1470c9eb3bdd48c3531df.values):
                val__6be7ce35d9e1470c9eb3bdd48c3531df = val__6be7ce35d9e1470c9eb3bdd48c3531df.values
            if isinstance(val__6be7ce35d9e1470c9eb3bdd48c3531df, nn.Parameter):
                self.p__6be7ce35d9e1470c9eb3bdd48c3531df = val__6be7ce35d9e1470c9eb3bdd48c3531df
            else:
                if not isinstance(val__6be7ce35d9e1470c9eb3bdd48c3531df, torch.Tensor):
                    val__6be7ce35d9e1470c9eb3bdd48c3531df = torch.tensor(val__6be7ce35d9e1470c9eb3bdd48c3531df, dtype=torch.float32)
                self.p__6be7ce35d9e1470c9eb3bdd48c3531df = nn.Parameter(val__6be7ce35d9e1470c9eb3bdd48c3531df, requires_grad=True)
        self.apply(self._init_weights)

    def forward(self, x=None, *args, **kwargs):
        # FORWARD KWARGS KEYS print statement removed for TorchDynamo compatibility
        # result = solid_init_func(cls, *args, **kwargs)
        df_0 = None if locals().get("None") is not None else kwargs.get("None", self.p_df_0)
        df_11 = (df_0 if df_0.ndim > 1 else df_0.view(-1, 1))[:, [0]]
        df_12 = torch.squeeze(df_11, 1)
        df_13 = df_12.to(torch.int8)
        _tensors_df_14 = [(x if x.ndim > 1 else x.view(-1, 1)) for x in [df_13]]
        _max_size_df_14 = max(x.size(0) for x in _tensors_df_14)
        _tensors_df_14 = [x.expand(_max_size_df_14, -1) if x.size(0) == 1 else x for x in _tensors_df_14]
        df_14 = torch.cat(_tensors_df_14, dim=1)
        df_15 = (df_14 if df_14.ndim > 1 else df_14.view(-1, 1))[:, [0]]
        df_16 = torch.squeeze(df_15, 1)
        return df_16

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)