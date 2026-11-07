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
        val_df_8 = init_data['df_8']
        if isinstance(val_df_8, nn.Parameter):
            self.p_df_8 = val_df_8
        else:
            self.p_df_8 = nn.Parameter(val_df_8, requires_grad=False)
        self.p_df_8.requires_grad = False
        val_df_9 = init_data['df_9']
        if isinstance(val_df_9, nn.Parameter):
            self.p_df_9 = val_df_9
        else:
            self.p_df_9 = nn.Parameter(val_df_9, requires_grad=False)
        self.p_df_9.requires_grad = False
        val_df_10 = init_data['df_10']
        if isinstance(val_df_10, nn.Parameter):
            self.p_df_10 = val_df_10
        else:
            self.p_df_10 = nn.Parameter(val_df_10, requires_grad=False)
        self.p_df_10.requires_grad = False
        val_df_11 = init_data['df_11']
        if isinstance(val_df_11, nn.Parameter):
            self.p_df_11 = val_df_11
        else:
            self.p_df_11 = nn.Parameter(val_df_11, requires_grad=False)
        self.p_df_11.requires_grad = False
        val_df_12 = init_data['df_12']
        if isinstance(val_df_12, nn.Parameter):
            self.p_df_12 = val_df_12
        else:
            self.p_df_12 = nn.Parameter(val_df_12, requires_grad=False)
        self.p_df_12.requires_grad = False
        val_df_13 = init_data['df_13']
        if isinstance(val_df_13, nn.Parameter):
            self.p_df_13 = val_df_13
        else:
            self.p_df_13 = nn.Parameter(val_df_13, requires_grad=False)
        self.p_df_13.requires_grad = False
        val_df_14 = init_data['df_14']
        if isinstance(val_df_14, nn.Parameter):
            self.p_df_14 = val_df_14
        else:
            self.p_df_14 = nn.Parameter(val_df_14, requires_grad=False)
        self.p_df_14.requires_grad = False
        val_df_15 = init_data['df_15']
        if isinstance(val_df_15, nn.Parameter):
            self.p_df_15 = val_df_15
        else:
            self.p_df_15 = nn.Parameter(val_df_15, requires_grad=False)
        self.p_df_15.requires_grad = False
        val_df_20 = init_data['df_20']
        if isinstance(val_df_20, nn.Parameter):
            self.p_df_20 = val_df_20
        else:
            self.p_df_20 = nn.Parameter(val_df_20, requires_grad=False)
        self.p_df_20.requires_grad = False
        val_df_21 = init_data['df_21']
        if isinstance(val_df_21, nn.Parameter):
            self.p_df_21 = val_df_21
        else:
            self.p_df_21 = nn.Parameter(val_df_21, requires_grad=False)
        self.p_df_21.requires_grad = False
        val_df_22 = init_data['df_22']
        if isinstance(val_df_22, nn.Parameter):
            self.p_df_22 = val_df_22
        else:
            self.p_df_22 = nn.Parameter(val_df_22, requires_grad=False)
        self.p_df_22.requires_grad = False
        val_df_23 = init_data['df_23']
        if isinstance(val_df_23, nn.Parameter):
            self.p_df_23 = val_df_23
        else:
            self.p_df_23 = nn.Parameter(val_df_23, requires_grad=False)
        self.p_df_23.requires_grad = False
        val_df_24 = init_data['df_24']
        if isinstance(val_df_24, nn.Parameter):
            self.p_df_24 = val_df_24
        else:
            self.p_df_24 = nn.Parameter(val_df_24, requires_grad=False)
        self.p_df_24.requires_grad = False
        val_df_25 = init_data['df_25']
        if isinstance(val_df_25, nn.Parameter):
            self.p_df_25 = val_df_25
        else:
            self.p_df_25 = nn.Parameter(val_df_25, requires_grad=False)
        self.p_df_25.requires_grad = False
        val_df_26 = init_data['df_26']
        if isinstance(val_df_26, nn.Parameter):
            self.p_df_26 = val_df_26
        else:
            self.p_df_26 = nn.Parameter(val_df_26, requires_grad=False)
        self.p_df_26.requires_grad = False
        val_df_27 = init_data['df_27']
        if isinstance(val_df_27, nn.Parameter):
            self.p_df_27 = val_df_27
        else:
            self.p_df_27 = nn.Parameter(val_df_27, requires_grad=False)
        self.p_df_27.requires_grad = False
        val_df_29 = init_data['df_29']
        if isinstance(val_df_29, nn.Parameter):
            self.p_df_29 = val_df_29
        else:
            self.p_df_29 = nn.Parameter(val_df_29, requires_grad=False)
        self.p_df_29.requires_grad = False
        val_df_30 = init_data['df_30']
        if isinstance(val_df_30, nn.Parameter):
            self.p_df_30 = val_df_30
        else:
            self.p_df_30 = nn.Parameter(val_df_30, requires_grad=False)
        self.p_df_30.requires_grad = False
        val_df_31 = init_data['df_31']
        if isinstance(val_df_31, nn.Parameter):
            self.p_df_31 = val_df_31
        else:
            self.p_df_31 = nn.Parameter(val_df_31, requires_grad=False)
        self.p_df_31.requires_grad = False
        val_df_32 = init_data['df_32']
        if isinstance(val_df_32, nn.Parameter):
            self.p_df_32 = val_df_32
        else:
            self.p_df_32 = nn.Parameter(val_df_32, requires_grad=False)
        self.p_df_32.requires_grad = False
        val_df_33 = init_data['df_33']
        if isinstance(val_df_33, nn.Parameter):
            self.p_df_33 = val_df_33
        else:
            self.p_df_33 = nn.Parameter(val_df_33, requires_grad=False)
        self.p_df_33.requires_grad = False
        val_df_34 = init_data['df_34']
        if isinstance(val_df_34, nn.Parameter):
            self.p_df_34 = val_df_34
        else:
            self.p_df_34 = nn.Parameter(val_df_34, requires_grad=False)
        self.p_df_34.requires_grad = False
        val_df_35 = init_data['df_35']
        if isinstance(val_df_35, nn.Parameter):
            self.p_df_35 = val_df_35
        else:
            self.p_df_35 = nn.Parameter(val_df_35, requires_grad=False)
        self.p_df_35.requires_grad = False
        val_df_36 = init_data['df_36']
        if isinstance(val_df_36, nn.Parameter):
            self.p_df_36 = val_df_36
        else:
            self.p_df_36 = nn.Parameter(val_df_36, requires_grad=False)
        self.p_df_36.requires_grad = False
        val_df_38 = init_data['df_38']
        if isinstance(val_df_38, nn.Parameter):
            self.p_df_38 = val_df_38
        else:
            self.p_df_38 = nn.Parameter(val_df_38, requires_grad=False)
        self.p_df_38.requires_grad = False
        val_df_39 = init_data['df_39']
        if isinstance(val_df_39, nn.Parameter):
            self.p_df_39 = val_df_39
        else:
            self.p_df_39 = nn.Parameter(val_df_39, requires_grad=False)
        self.p_df_39.requires_grad = False
        val_df_40 = init_data['df_40']
        if isinstance(val_df_40, nn.Parameter):
            self.p_df_40 = val_df_40
        else:
            self.p_df_40 = nn.Parameter(val_df_40, requires_grad=False)
        self.p_df_40.requires_grad = False
        val_df_41 = init_data['df_41']
        if isinstance(val_df_41, nn.Parameter):
            self.p_df_41 = val_df_41
        else:
            self.p_df_41 = nn.Parameter(val_df_41, requires_grad=False)
        self.p_df_41.requires_grad = False
        val_df_42 = init_data['df_42']
        if isinstance(val_df_42, nn.Parameter):
            self.p_df_42 = val_df_42
        else:
            self.p_df_42 = nn.Parameter(val_df_42, requires_grad=False)
        self.p_df_42.requires_grad = False
        val_df_43 = init_data['df_43']
        if isinstance(val_df_43, nn.Parameter):
            self.p_df_43 = val_df_43
        else:
            self.p_df_43 = nn.Parameter(val_df_43, requires_grad=False)
        self.p_df_43.requires_grad = False
        val_df_44 = init_data['df_44']
        if isinstance(val_df_44, nn.Parameter):
            self.p_df_44 = val_df_44
        else:
            self.p_df_44 = nn.Parameter(val_df_44, requires_grad=False)
        self.p_df_44.requires_grad = False
        val_df_45 = init_data['df_45']
        if isinstance(val_df_45, nn.Parameter):
            self.p_df_45 = val_df_45
        else:
            self.p_df_45 = nn.Parameter(val_df_45, requires_grad=False)
        self.p_df_45.requires_grad = False
        self.apply(self._init_weights)

    def forward(self, x):
        # unknown op type: external_tensor
        
        # result_locals = exec_globals['execute_script'](full_context)
        df_46 = self.p_df_38[-7:]
        return df_46

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)