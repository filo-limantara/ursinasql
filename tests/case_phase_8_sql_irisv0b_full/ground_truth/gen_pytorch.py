import torch
import torch.nn as nn
import torch.nn.functional as F
from ursina_torch import TrainingSpec, BaseEstimator, BaseClassifier, BaseRegressor, BaseTransformer, BaseClusterer, BaseMetaEstimator
import ursina_torch as pp
import ursina_sql.ops as _ops
import ursina_sql.embeddings as _emb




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
        if isinstance(val_df_0, nn.Parameter):
            self.p_df_0 = val_df_0
        else:
            self.p_df_0 = nn.Parameter(val_df_0, requires_grad=False)
        self.p_df_0.requires_grad = False
        val_df_1 = init_data['df_1']
        if isinstance(val_df_1, nn.Parameter):
            self.p_df_1 = val_df_1
        else:
            self.p_df_1 = nn.Parameter(val_df_1, requires_grad=False)
        self.p_df_1.requires_grad = False
        val_df_2 = init_data['df_2']
        if isinstance(val_df_2, nn.Parameter):
            self.p_df_2 = val_df_2
        else:
            self.p_df_2 = nn.Parameter(val_df_2, requires_grad=False)
        self.p_df_2.requires_grad = False
        val_df_3 = init_data['df_3']
        if isinstance(val_df_3, nn.Parameter):
            self.p_df_3 = val_df_3
        else:
            self.p_df_3 = nn.Parameter(val_df_3, requires_grad=False)
        self.p_df_3.requires_grad = False
        val_df_4 = init_data['df_4']
        if isinstance(val_df_4, nn.Parameter):
            self.p_df_4 = val_df_4
        else:
            self.p_df_4 = nn.Parameter(val_df_4, requires_grad=False)
        self.p_df_4.requires_grad = False
        val_df_5 = init_data['df_5']
        if isinstance(val_df_5, nn.Parameter):
            self.p_df_5 = val_df_5
        else:
            self.p_df_5 = nn.Parameter(val_df_5, requires_grad=False)
        self.p_df_5.requires_grad = False
        val_df_6 = init_data['df_6']
        if isinstance(val_df_6, nn.Parameter):
            self.p_df_6 = val_df_6
        else:
            self.p_df_6 = nn.Parameter(val_df_6, requires_grad=False)
        self.p_df_6.requires_grad = False
        val_df_7 = init_data['df_7']
        if isinstance(val_df_7, nn.Parameter):
            self.p_df_7 = val_df_7
        else:
            self.p_df_7 = nn.Parameter(val_df_7, requires_grad=False)
        self.p_df_7.requires_grad = False
        self.apply(self._init_weights)

    def forward(self, x):
        # unknown op type: external_tensor
        
        # result_locals = exec_globals['execute_script'](full_context)
        df_8 = (self.p_df_0 if self.p_df_0.ndim > 1 else self.p_df_0.view(-1, 1))[:, [0]]
        df_9 = torch.squeeze(df_8, 1)
        df_10 = torch.gt(df_9, 0)
        df_11 = (self.p_df_0 if self.p_df_0.ndim > 1 else self.p_df_0.view(-1, 1))[:, [2]]
        df_12 = torch.squeeze(df_11, 1)
        df_13 = torch.gt(df_12, 0.5)
        df_14 = torch.bitwise_and(df_10, df_13)
        df_15 = self.p_df_0[df_14.reshape(-1) > 0]
        df_16 = (df_15 if df_15.ndim > 1 else df_15.view(-1, 1))[:, [0]]
        df_17 = torch.squeeze(df_16, 1)
        df_18 = (df_15 if df_15.ndim > 1 else df_15.view(-1, 1))[:, [2]]
        df_19 = torch.squeeze(df_18, 1)
        df_20 = (df_15 if df_15.ndim > 1 else df_15.view(-1, 1))[:, [1]]
        df_21 = torch.squeeze(df_20, 1)
        df_22 = (df_15 if df_15.ndim > 1 else df_15.view(-1, 1))[:, [3]]
        df_23 = torch.squeeze(df_22, 1)
        _c_objs_df_24 = [x if x.ndim > 1 else x.view(-1, 1) for x in [df_17, df_19, df_21, df_23]]
        _max_b_df_24 = max([x.shape[0] for x in _c_objs_df_24])
        df_24 = torch.cat([x.expand(_max_b_df_24, -1) for x in _c_objs_df_24], dim=1)
        return df_24

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)