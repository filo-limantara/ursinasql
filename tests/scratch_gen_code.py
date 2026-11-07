import torch
import torch.nn as nn
import torch.nn.functional as F
from ursina_torch import TrainingSpec, BaseEstimator, BaseClassifier, BaseRegressor, BaseTransformer, BaseClusterer, BaseMetaEstimator
import ursina_torch as pp
import ursina_sql.ops as _ops
import ursina_sql.embeddings as _emb




class Model(BaseClassifier, nn.Module):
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
            self.p_df_0 = nn.Parameter(val_df_0, requires_grad=False)
        self.p_df_0.requires_grad = False
        val_df_1 = init_data['df_1']
        if hasattr(val_df_1, "_data_tensor") and val_df_1._data_tensor is not None:
            val_df_1 = val_df_1._data_tensor
        elif hasattr(val_df_1, "values") and not callable(val_df_1.values):
            val_df_1 = val_df_1.values
        if isinstance(val_df_1, nn.Parameter):
            self.p_df_1 = val_df_1
        else:
            self.p_df_1 = nn.Parameter(val_df_1, requires_grad=False)
        self.p_df_1.requires_grad = False
        val__7ee45277bdb047a188ce00e53fee8616 = init_data['_7ee45277bdb047a188ce00e53fee8616']
        if hasattr(val__7ee45277bdb047a188ce00e53fee8616, "_data_tensor") and val__7ee45277bdb047a188ce00e53fee8616._data_tensor is not None:
            val__7ee45277bdb047a188ce00e53fee8616 = val__7ee45277bdb047a188ce00e53fee8616._data_tensor
        elif hasattr(val__7ee45277bdb047a188ce00e53fee8616, "values") and not callable(val__7ee45277bdb047a188ce00e53fee8616.values):
            val__7ee45277bdb047a188ce00e53fee8616 = val__7ee45277bdb047a188ce00e53fee8616.values
        if isinstance(val__7ee45277bdb047a188ce00e53fee8616, nn.Parameter):
            self.p__7ee45277bdb047a188ce00e53fee8616 = val__7ee45277bdb047a188ce00e53fee8616
        else:
            self.p__7ee45277bdb047a188ce00e53fee8616 = nn.Parameter(val__7ee45277bdb047a188ce00e53fee8616, requires_grad=False)
        self.p__7ee45277bdb047a188ce00e53fee8616.requires_grad = False
        val_b07a35f7b90245e1ba96213f95cab856 = init_data['b07a35f7b90245e1ba96213f95cab856']
        if hasattr(val_b07a35f7b90245e1ba96213f95cab856, "_data_tensor") and val_b07a35f7b90245e1ba96213f95cab856._data_tensor is not None:
            val_b07a35f7b90245e1ba96213f95cab856 = val_b07a35f7b90245e1ba96213f95cab856._data_tensor
        elif hasattr(val_b07a35f7b90245e1ba96213f95cab856, "values") and not callable(val_b07a35f7b90245e1ba96213f95cab856.values):
            val_b07a35f7b90245e1ba96213f95cab856 = val_b07a35f7b90245e1ba96213f95cab856.values
        if isinstance(val_b07a35f7b90245e1ba96213f95cab856, nn.Parameter):
            self.p_b07a35f7b90245e1ba96213f95cab856 = val_b07a35f7b90245e1ba96213f95cab856
        else:
            self.p_b07a35f7b90245e1ba96213f95cab856 = nn.Parameter(val_b07a35f7b90245e1ba96213f95cab856, requires_grad=False)
        self.p_b07a35f7b90245e1ba96213f95cab856.requires_grad = False
        val__8af43101b9de43fdb0c19cb415863b98 = init_data.get("_8af43101b9de43fdb0c19cb415863b98")
        if val__8af43101b9de43fdb0c19cb415863b98 is not None:
            if hasattr(val__8af43101b9de43fdb0c19cb415863b98, "_data_tensor") and val__8af43101b9de43fdb0c19cb415863b98._data_tensor is not None:
                val__8af43101b9de43fdb0c19cb415863b98 = val__8af43101b9de43fdb0c19cb415863b98._data_tensor
            elif hasattr(val__8af43101b9de43fdb0c19cb415863b98, "values") and not callable(val__8af43101b9de43fdb0c19cb415863b98.values):
                val__8af43101b9de43fdb0c19cb415863b98 = val__8af43101b9de43fdb0c19cb415863b98.values
            if isinstance(val__8af43101b9de43fdb0c19cb415863b98, nn.Parameter):
                self.p__8af43101b9de43fdb0c19cb415863b98 = val__8af43101b9de43fdb0c19cb415863b98
            else:
                self.p__8af43101b9de43fdb0c19cb415863b98 = nn.Parameter(val__8af43101b9de43fdb0c19cb415863b98, requires_grad=True)
        val_df_features = init_data.get("df_features")
        if val_df_features is not None:
            if hasattr(val_df_features, "_data_tensor") and val_df_features._data_tensor is not None:
                val_df_features = val_df_features._data_tensor
            elif hasattr(val_df_features, "values") and not callable(val_df_features.values):
                val_df_features = val_df_features.values
            if isinstance(val_df_features, nn.Parameter):
                self.p_df_features = val_df_features
            else:
                self.p_df_features = nn.Parameter(val_df_features, requires_grad=True)
        val_de6ca052ce944de897042aeafbb7e353 = init_data.get("de6ca052ce944de897042aeafbb7e353")
        if val_de6ca052ce944de897042aeafbb7e353 is not None:
            if hasattr(val_de6ca052ce944de897042aeafbb7e353, "_data_tensor") and val_de6ca052ce944de897042aeafbb7e353._data_tensor is not None:
                val_de6ca052ce944de897042aeafbb7e353 = val_de6ca052ce944de897042aeafbb7e353._data_tensor
            elif hasattr(val_de6ca052ce944de897042aeafbb7e353, "values") and not callable(val_de6ca052ce944de897042aeafbb7e353.values):
                val_de6ca052ce944de897042aeafbb7e353 = val_de6ca052ce944de897042aeafbb7e353.values
            if isinstance(val_de6ca052ce944de897042aeafbb7e353, nn.Parameter):
                self.p_de6ca052ce944de897042aeafbb7e353 = val_de6ca052ce944de897042aeafbb7e353
            else:
                self.p_de6ca052ce944de897042aeafbb7e353 = nn.Parameter(val_de6ca052ce944de897042aeafbb7e353, requires_grad=True)
        val_df_target = init_data.get("df_target")
        if val_df_target is not None:
            if hasattr(val_df_target, "_data_tensor") and val_df_target._data_tensor is not None:
                val_df_target = val_df_target._data_tensor
            elif hasattr(val_df_target, "values") and not callable(val_df_target.values):
                val_df_target = val_df_target.values
            if isinstance(val_df_target, nn.Parameter):
                self.p_df_target = val_df_target
            else:
                self.p_df_target = nn.Parameter(val_df_target, requires_grad=True)
        val__7ee45277bdb047a188ce00e53fee8616 = init_data.get("_7ee45277bdb047a188ce00e53fee8616")
        if val__7ee45277bdb047a188ce00e53fee8616 is not None:
            if hasattr(val__7ee45277bdb047a188ce00e53fee8616, "_data_tensor") and val__7ee45277bdb047a188ce00e53fee8616._data_tensor is not None:
                val__7ee45277bdb047a188ce00e53fee8616 = val__7ee45277bdb047a188ce00e53fee8616._data_tensor
            elif hasattr(val__7ee45277bdb047a188ce00e53fee8616, "values") and not callable(val__7ee45277bdb047a188ce00e53fee8616.values):
                val__7ee45277bdb047a188ce00e53fee8616 = val__7ee45277bdb047a188ce00e53fee8616.values
            if isinstance(val__7ee45277bdb047a188ce00e53fee8616, nn.Parameter):
                self.p__7ee45277bdb047a188ce00e53fee8616 = val__7ee45277bdb047a188ce00e53fee8616
            else:
                self.p__7ee45277bdb047a188ce00e53fee8616 = nn.Parameter(val__7ee45277bdb047a188ce00e53fee8616, requires_grad=True)
        val__3a277ee1316e4fa7ba413d4013f71fc0 = init_data.get("_3a277ee1316e4fa7ba413d4013f71fc0")
        if val__3a277ee1316e4fa7ba413d4013f71fc0 is not None:
            if hasattr(val__3a277ee1316e4fa7ba413d4013f71fc0, "_data_tensor") and val__3a277ee1316e4fa7ba413d4013f71fc0._data_tensor is not None:
                val__3a277ee1316e4fa7ba413d4013f71fc0 = val__3a277ee1316e4fa7ba413d4013f71fc0._data_tensor
            elif hasattr(val__3a277ee1316e4fa7ba413d4013f71fc0, "values") and not callable(val__3a277ee1316e4fa7ba413d4013f71fc0.values):
                val__3a277ee1316e4fa7ba413d4013f71fc0 = val__3a277ee1316e4fa7ba413d4013f71fc0.values
            if isinstance(val__3a277ee1316e4fa7ba413d4013f71fc0, nn.Parameter):
                self.p__3a277ee1316e4fa7ba413d4013f71fc0 = val__3a277ee1316e4fa7ba413d4013f71fc0
            else:
                self.p__3a277ee1316e4fa7ba413d4013f71fc0 = nn.Parameter(val__3a277ee1316e4fa7ba413d4013f71fc0, requires_grad=True)
        val_b07a35f7b90245e1ba96213f95cab856 = init_data.get("b07a35f7b90245e1ba96213f95cab856")
        if val_b07a35f7b90245e1ba96213f95cab856 is not None:
            if hasattr(val_b07a35f7b90245e1ba96213f95cab856, "_data_tensor") and val_b07a35f7b90245e1ba96213f95cab856._data_tensor is not None:
                val_b07a35f7b90245e1ba96213f95cab856 = val_b07a35f7b90245e1ba96213f95cab856._data_tensor
            elif hasattr(val_b07a35f7b90245e1ba96213f95cab856, "values") and not callable(val_b07a35f7b90245e1ba96213f95cab856.values):
                val_b07a35f7b90245e1ba96213f95cab856 = val_b07a35f7b90245e1ba96213f95cab856.values
            if isinstance(val_b07a35f7b90245e1ba96213f95cab856, nn.Parameter):
                self.p_b07a35f7b90245e1ba96213f95cab856 = val_b07a35f7b90245e1ba96213f95cab856
            else:
                self.p_b07a35f7b90245e1ba96213f95cab856 = nn.Parameter(val_b07a35f7b90245e1ba96213f95cab856, requires_grad=True)
        val__083dd1c1ee564580a84bc0ff41d6d8a4 = init_data.get("_083dd1c1ee564580a84bc0ff41d6d8a4")
        if val__083dd1c1ee564580a84bc0ff41d6d8a4 is not None:
            if hasattr(val__083dd1c1ee564580a84bc0ff41d6d8a4, "_data_tensor") and val__083dd1c1ee564580a84bc0ff41d6d8a4._data_tensor is not None:
                val__083dd1c1ee564580a84bc0ff41d6d8a4 = val__083dd1c1ee564580a84bc0ff41d6d8a4._data_tensor
            elif hasattr(val__083dd1c1ee564580a84bc0ff41d6d8a4, "values") and not callable(val__083dd1c1ee564580a84bc0ff41d6d8a4.values):
                val__083dd1c1ee564580a84bc0ff41d6d8a4 = val__083dd1c1ee564580a84bc0ff41d6d8a4.values
            if isinstance(val__083dd1c1ee564580a84bc0ff41d6d8a4, nn.Parameter):
                self.p__083dd1c1ee564580a84bc0ff41d6d8a4 = val__083dd1c1ee564580a84bc0ff41d6d8a4
            else:
                self.p__083dd1c1ee564580a84bc0ff41d6d8a4 = nn.Parameter(val__083dd1c1ee564580a84bc0ff41d6d8a4, requires_grad=True)
        val__4e523d4eb80149bd8e147f716eb6a769 = init_data.get("_4e523d4eb80149bd8e147f716eb6a769")
        if val__4e523d4eb80149bd8e147f716eb6a769 is not None:
            if hasattr(val__4e523d4eb80149bd8e147f716eb6a769, "_data_tensor") and val__4e523d4eb80149bd8e147f716eb6a769._data_tensor is not None:
                val__4e523d4eb80149bd8e147f716eb6a769 = val__4e523d4eb80149bd8e147f716eb6a769._data_tensor
            elif hasattr(val__4e523d4eb80149bd8e147f716eb6a769, "values") and not callable(val__4e523d4eb80149bd8e147f716eb6a769.values):
                val__4e523d4eb80149bd8e147f716eb6a769 = val__4e523d4eb80149bd8e147f716eb6a769.values
            if isinstance(val__4e523d4eb80149bd8e147f716eb6a769, nn.Parameter):
                self.p__4e523d4eb80149bd8e147f716eb6a769 = val__4e523d4eb80149bd8e147f716eb6a769
            else:
                self.p__4e523d4eb80149bd8e147f716eb6a769 = nn.Parameter(val__4e523d4eb80149bd8e147f716eb6a769, requires_grad=True)
        val_fa10f7c2c6844d12a209ceb762765321 = init_data.get("fa10f7c2c6844d12a209ceb762765321")
        if val_fa10f7c2c6844d12a209ceb762765321 is not None:
            if hasattr(val_fa10f7c2c6844d12a209ceb762765321, "_data_tensor") and val_fa10f7c2c6844d12a209ceb762765321._data_tensor is not None:
                val_fa10f7c2c6844d12a209ceb762765321 = val_fa10f7c2c6844d12a209ceb762765321._data_tensor
            elif hasattr(val_fa10f7c2c6844d12a209ceb762765321, "values") and not callable(val_fa10f7c2c6844d12a209ceb762765321.values):
                val_fa10f7c2c6844d12a209ceb762765321 = val_fa10f7c2c6844d12a209ceb762765321.values
            if isinstance(val_fa10f7c2c6844d12a209ceb762765321, nn.Parameter):
                self.p_fa10f7c2c6844d12a209ceb762765321 = val_fa10f7c2c6844d12a209ceb762765321
            else:
                self.p_fa10f7c2c6844d12a209ceb762765321 = nn.Parameter(val_fa10f7c2c6844d12a209ceb762765321, requires_grad=True)
        val_ec048cac26644c40988feffeecdec31c = init_data.get("ec048cac26644c40988feffeecdec31c")
        if val_ec048cac26644c40988feffeecdec31c is not None:
            if hasattr(val_ec048cac26644c40988feffeecdec31c, "_data_tensor") and val_ec048cac26644c40988feffeecdec31c._data_tensor is not None:
                val_ec048cac26644c40988feffeecdec31c = val_ec048cac26644c40988feffeecdec31c._data_tensor
            elif hasattr(val_ec048cac26644c40988feffeecdec31c, "values") and not callable(val_ec048cac26644c40988feffeecdec31c.values):
                val_ec048cac26644c40988feffeecdec31c = val_ec048cac26644c40988feffeecdec31c.values
            if isinstance(val_ec048cac26644c40988feffeecdec31c, nn.Parameter):
                self.p_ec048cac26644c40988feffeecdec31c = val_ec048cac26644c40988feffeecdec31c
            else:
                self.p_ec048cac26644c40988feffeecdec31c = nn.Parameter(val_ec048cac26644c40988feffeecdec31c, requires_grad=True)
        val__4782ae1decb14255999e75b1b65b9df0 = init_data.get("_4782ae1decb14255999e75b1b65b9df0")
        if val__4782ae1decb14255999e75b1b65b9df0 is not None:
            if hasattr(val__4782ae1decb14255999e75b1b65b9df0, "_data_tensor") and val__4782ae1decb14255999e75b1b65b9df0._data_tensor is not None:
                val__4782ae1decb14255999e75b1b65b9df0 = val__4782ae1decb14255999e75b1b65b9df0._data_tensor
            elif hasattr(val__4782ae1decb14255999e75b1b65b9df0, "values") and not callable(val__4782ae1decb14255999e75b1b65b9df0.values):
                val__4782ae1decb14255999e75b1b65b9df0 = val__4782ae1decb14255999e75b1b65b9df0.values
            if isinstance(val__4782ae1decb14255999e75b1b65b9df0, nn.Parameter):
                self.p__4782ae1decb14255999e75b1b65b9df0 = val__4782ae1decb14255999e75b1b65b9df0
            else:
                self.p__4782ae1decb14255999e75b1b65b9df0 = nn.Parameter(val__4782ae1decb14255999e75b1b65b9df0, requires_grad=True)
        val_ef18e67889ff4a489487d8d0291c1f90 = init_data.get("ef18e67889ff4a489487d8d0291c1f90")
        if val_ef18e67889ff4a489487d8d0291c1f90 is not None:
            if hasattr(val_ef18e67889ff4a489487d8d0291c1f90, "_data_tensor") and val_ef18e67889ff4a489487d8d0291c1f90._data_tensor is not None:
                val_ef18e67889ff4a489487d8d0291c1f90 = val_ef18e67889ff4a489487d8d0291c1f90._data_tensor
            elif hasattr(val_ef18e67889ff4a489487d8d0291c1f90, "values") and not callable(val_ef18e67889ff4a489487d8d0291c1f90.values):
                val_ef18e67889ff4a489487d8d0291c1f90 = val_ef18e67889ff4a489487d8d0291c1f90.values
            if isinstance(val_ef18e67889ff4a489487d8d0291c1f90, nn.Parameter):
                self.p_ef18e67889ff4a489487d8d0291c1f90 = val_ef18e67889ff4a489487d8d0291c1f90
            else:
                self.p_ef18e67889ff4a489487d8d0291c1f90 = nn.Parameter(val_ef18e67889ff4a489487d8d0291c1f90, requires_grad=True)
        val_e8a7b7f3f3ea4411aa6e7de0c46262e1 = init_data.get("e8a7b7f3f3ea4411aa6e7de0c46262e1")
        if val_e8a7b7f3f3ea4411aa6e7de0c46262e1 is not None:
            if hasattr(val_e8a7b7f3f3ea4411aa6e7de0c46262e1, "_data_tensor") and val_e8a7b7f3f3ea4411aa6e7de0c46262e1._data_tensor is not None:
                val_e8a7b7f3f3ea4411aa6e7de0c46262e1 = val_e8a7b7f3f3ea4411aa6e7de0c46262e1._data_tensor
            elif hasattr(val_e8a7b7f3f3ea4411aa6e7de0c46262e1, "values") and not callable(val_e8a7b7f3f3ea4411aa6e7de0c46262e1.values):
                val_e8a7b7f3f3ea4411aa6e7de0c46262e1 = val_e8a7b7f3f3ea4411aa6e7de0c46262e1.values
            if isinstance(val_e8a7b7f3f3ea4411aa6e7de0c46262e1, nn.Parameter):
                self.p_e8a7b7f3f3ea4411aa6e7de0c46262e1 = val_e8a7b7f3f3ea4411aa6e7de0c46262e1
            else:
                self.p_e8a7b7f3f3ea4411aa6e7de0c46262e1 = nn.Parameter(val_e8a7b7f3f3ea4411aa6e7de0c46262e1, requires_grad=True)
        val__15867572b039480cbc3bf6c18ac1169b = init_data.get("_15867572b039480cbc3bf6c18ac1169b")
        if val__15867572b039480cbc3bf6c18ac1169b is not None:
            if hasattr(val__15867572b039480cbc3bf6c18ac1169b, "_data_tensor") and val__15867572b039480cbc3bf6c18ac1169b._data_tensor is not None:
                val__15867572b039480cbc3bf6c18ac1169b = val__15867572b039480cbc3bf6c18ac1169b._data_tensor
            elif hasattr(val__15867572b039480cbc3bf6c18ac1169b, "values") and not callable(val__15867572b039480cbc3bf6c18ac1169b.values):
                val__15867572b039480cbc3bf6c18ac1169b = val__15867572b039480cbc3bf6c18ac1169b.values
            if isinstance(val__15867572b039480cbc3bf6c18ac1169b, nn.Parameter):
                self.p__15867572b039480cbc3bf6c18ac1169b = val__15867572b039480cbc3bf6c18ac1169b
            else:
                self.p__15867572b039480cbc3bf6c18ac1169b = nn.Parameter(val__15867572b039480cbc3bf6c18ac1169b, requires_grad=True)
        val_c3d07086b99a413092c1d30c8322db2d = init_data.get("c3d07086b99a413092c1d30c8322db2d")
        if val_c3d07086b99a413092c1d30c8322db2d is not None:
            if hasattr(val_c3d07086b99a413092c1d30c8322db2d, "_data_tensor") and val_c3d07086b99a413092c1d30c8322db2d._data_tensor is not None:
                val_c3d07086b99a413092c1d30c8322db2d = val_c3d07086b99a413092c1d30c8322db2d._data_tensor
            elif hasattr(val_c3d07086b99a413092c1d30c8322db2d, "values") and not callable(val_c3d07086b99a413092c1d30c8322db2d.values):
                val_c3d07086b99a413092c1d30c8322db2d = val_c3d07086b99a413092c1d30c8322db2d.values
            if isinstance(val_c3d07086b99a413092c1d30c8322db2d, nn.Parameter):
                self.p_c3d07086b99a413092c1d30c8322db2d = val_c3d07086b99a413092c1d30c8322db2d
            else:
                self.p_c3d07086b99a413092c1d30c8322db2d = nn.Parameter(val_c3d07086b99a413092c1d30c8322db2d, requires_grad=True)
        val__81be325808fe4267a66ba9f4c3fe239a = init_data.get("_81be325808fe4267a66ba9f4c3fe239a")
        if val__81be325808fe4267a66ba9f4c3fe239a is not None:
            if hasattr(val__81be325808fe4267a66ba9f4c3fe239a, "_data_tensor") and val__81be325808fe4267a66ba9f4c3fe239a._data_tensor is not None:
                val__81be325808fe4267a66ba9f4c3fe239a = val__81be325808fe4267a66ba9f4c3fe239a._data_tensor
            elif hasattr(val__81be325808fe4267a66ba9f4c3fe239a, "values") and not callable(val__81be325808fe4267a66ba9f4c3fe239a.values):
                val__81be325808fe4267a66ba9f4c3fe239a = val__81be325808fe4267a66ba9f4c3fe239a.values
            if isinstance(val__81be325808fe4267a66ba9f4c3fe239a, nn.Parameter):
                self.p__81be325808fe4267a66ba9f4c3fe239a = val__81be325808fe4267a66ba9f4c3fe239a
            else:
                self.p__81be325808fe4267a66ba9f4c3fe239a = nn.Parameter(val__81be325808fe4267a66ba9f4c3fe239a, requires_grad=True)
        val_b34f5be197474f8ea35f4c04d5c3df93 = init_data.get("b34f5be197474f8ea35f4c04d5c3df93")
        if val_b34f5be197474f8ea35f4c04d5c3df93 is not None:
            if hasattr(val_b34f5be197474f8ea35f4c04d5c3df93, "_data_tensor") and val_b34f5be197474f8ea35f4c04d5c3df93._data_tensor is not None:
                val_b34f5be197474f8ea35f4c04d5c3df93 = val_b34f5be197474f8ea35f4c04d5c3df93._data_tensor
            elif hasattr(val_b34f5be197474f8ea35f4c04d5c3df93, "values") and not callable(val_b34f5be197474f8ea35f4c04d5c3df93.values):
                val_b34f5be197474f8ea35f4c04d5c3df93 = val_b34f5be197474f8ea35f4c04d5c3df93.values
            if isinstance(val_b34f5be197474f8ea35f4c04d5c3df93, nn.Parameter):
                self.p_b34f5be197474f8ea35f4c04d5c3df93 = val_b34f5be197474f8ea35f4c04d5c3df93
            else:
                self.p_b34f5be197474f8ea35f4c04d5c3df93 = nn.Parameter(val_b34f5be197474f8ea35f4c04d5c3df93, requires_grad=True)
        val__0348121d97c14aeeadbfa745ce3f171a = init_data.get("_0348121d97c14aeeadbfa745ce3f171a")
        if val__0348121d97c14aeeadbfa745ce3f171a is not None:
            if hasattr(val__0348121d97c14aeeadbfa745ce3f171a, "_data_tensor") and val__0348121d97c14aeeadbfa745ce3f171a._data_tensor is not None:
                val__0348121d97c14aeeadbfa745ce3f171a = val__0348121d97c14aeeadbfa745ce3f171a._data_tensor
            elif hasattr(val__0348121d97c14aeeadbfa745ce3f171a, "values") and not callable(val__0348121d97c14aeeadbfa745ce3f171a.values):
                val__0348121d97c14aeeadbfa745ce3f171a = val__0348121d97c14aeeadbfa745ce3f171a.values
            if isinstance(val__0348121d97c14aeeadbfa745ce3f171a, nn.Parameter):
                self.p__0348121d97c14aeeadbfa745ce3f171a = val__0348121d97c14aeeadbfa745ce3f171a
            else:
                self.p__0348121d97c14aeeadbfa745ce3f171a = nn.Parameter(val__0348121d97c14aeeadbfa745ce3f171a, requires_grad=True)
        val_edbf2841ba734bd1a2e185b4f2ff4fc7 = init_data.get("edbf2841ba734bd1a2e185b4f2ff4fc7")
        if val_edbf2841ba734bd1a2e185b4f2ff4fc7 is not None:
            if hasattr(val_edbf2841ba734bd1a2e185b4f2ff4fc7, "_data_tensor") and val_edbf2841ba734bd1a2e185b4f2ff4fc7._data_tensor is not None:
                val_edbf2841ba734bd1a2e185b4f2ff4fc7 = val_edbf2841ba734bd1a2e185b4f2ff4fc7._data_tensor
            elif hasattr(val_edbf2841ba734bd1a2e185b4f2ff4fc7, "values") and not callable(val_edbf2841ba734bd1a2e185b4f2ff4fc7.values):
                val_edbf2841ba734bd1a2e185b4f2ff4fc7 = val_edbf2841ba734bd1a2e185b4f2ff4fc7.values
            if isinstance(val_edbf2841ba734bd1a2e185b4f2ff4fc7, nn.Parameter):
                self.p_edbf2841ba734bd1a2e185b4f2ff4fc7 = val_edbf2841ba734bd1a2e185b4f2ff4fc7
            else:
                self.p_edbf2841ba734bd1a2e185b4f2ff4fc7 = nn.Parameter(val_edbf2841ba734bd1a2e185b4f2ff4fc7, requires_grad=True)
        val__6ca4a06621c54be8ac61a21e8b06f8b4 = init_data.get("_6ca4a06621c54be8ac61a21e8b06f8b4")
        if val__6ca4a06621c54be8ac61a21e8b06f8b4 is not None:
            if hasattr(val__6ca4a06621c54be8ac61a21e8b06f8b4, "_data_tensor") and val__6ca4a06621c54be8ac61a21e8b06f8b4._data_tensor is not None:
                val__6ca4a06621c54be8ac61a21e8b06f8b4 = val__6ca4a06621c54be8ac61a21e8b06f8b4._data_tensor
            elif hasattr(val__6ca4a06621c54be8ac61a21e8b06f8b4, "values") and not callable(val__6ca4a06621c54be8ac61a21e8b06f8b4.values):
                val__6ca4a06621c54be8ac61a21e8b06f8b4 = val__6ca4a06621c54be8ac61a21e8b06f8b4.values
            if isinstance(val__6ca4a06621c54be8ac61a21e8b06f8b4, nn.Parameter):
                self.p__6ca4a06621c54be8ac61a21e8b06f8b4 = val__6ca4a06621c54be8ac61a21e8b06f8b4
            else:
                self.p__6ca4a06621c54be8ac61a21e8b06f8b4 = nn.Parameter(val__6ca4a06621c54be8ac61a21e8b06f8b4, requires_grad=True)
        val__1353ddeaedd04eebac2f7e689d6f3792 = init_data.get("_1353ddeaedd04eebac2f7e689d6f3792")
        if val__1353ddeaedd04eebac2f7e689d6f3792 is not None:
            if hasattr(val__1353ddeaedd04eebac2f7e689d6f3792, "_data_tensor") and val__1353ddeaedd04eebac2f7e689d6f3792._data_tensor is not None:
                val__1353ddeaedd04eebac2f7e689d6f3792 = val__1353ddeaedd04eebac2f7e689d6f3792._data_tensor
            elif hasattr(val__1353ddeaedd04eebac2f7e689d6f3792, "values") and not callable(val__1353ddeaedd04eebac2f7e689d6f3792.values):
                val__1353ddeaedd04eebac2f7e689d6f3792 = val__1353ddeaedd04eebac2f7e689d6f3792.values
            if isinstance(val__1353ddeaedd04eebac2f7e689d6f3792, nn.Parameter):
                self.p__1353ddeaedd04eebac2f7e689d6f3792 = val__1353ddeaedd04eebac2f7e689d6f3792
            else:
                self.p__1353ddeaedd04eebac2f7e689d6f3792 = nn.Parameter(val__1353ddeaedd04eebac2f7e689d6f3792, requires_grad=True)
        val_cc2b7cb91bd54b67abe722121e7c9a80 = init_data.get("cc2b7cb91bd54b67abe722121e7c9a80")
        if val_cc2b7cb91bd54b67abe722121e7c9a80 is not None:
            if hasattr(val_cc2b7cb91bd54b67abe722121e7c9a80, "_data_tensor") and val_cc2b7cb91bd54b67abe722121e7c9a80._data_tensor is not None:
                val_cc2b7cb91bd54b67abe722121e7c9a80 = val_cc2b7cb91bd54b67abe722121e7c9a80._data_tensor
            elif hasattr(val_cc2b7cb91bd54b67abe722121e7c9a80, "values") and not callable(val_cc2b7cb91bd54b67abe722121e7c9a80.values):
                val_cc2b7cb91bd54b67abe722121e7c9a80 = val_cc2b7cb91bd54b67abe722121e7c9a80.values
            if isinstance(val_cc2b7cb91bd54b67abe722121e7c9a80, nn.Parameter):
                self.p_cc2b7cb91bd54b67abe722121e7c9a80 = val_cc2b7cb91bd54b67abe722121e7c9a80
            else:
                self.p_cc2b7cb91bd54b67abe722121e7c9a80 = nn.Parameter(val_cc2b7cb91bd54b67abe722121e7c9a80, requires_grad=True)
        val__9e1e1b497c3e48fbb23b4864a042dcf1 = init_data.get("_9e1e1b497c3e48fbb23b4864a042dcf1")
        if val__9e1e1b497c3e48fbb23b4864a042dcf1 is not None:
            if hasattr(val__9e1e1b497c3e48fbb23b4864a042dcf1, "_data_tensor") and val__9e1e1b497c3e48fbb23b4864a042dcf1._data_tensor is not None:
                val__9e1e1b497c3e48fbb23b4864a042dcf1 = val__9e1e1b497c3e48fbb23b4864a042dcf1._data_tensor
            elif hasattr(val__9e1e1b497c3e48fbb23b4864a042dcf1, "values") and not callable(val__9e1e1b497c3e48fbb23b4864a042dcf1.values):
                val__9e1e1b497c3e48fbb23b4864a042dcf1 = val__9e1e1b497c3e48fbb23b4864a042dcf1.values
            if isinstance(val__9e1e1b497c3e48fbb23b4864a042dcf1, nn.Parameter):
                self.p__9e1e1b497c3e48fbb23b4864a042dcf1 = val__9e1e1b497c3e48fbb23b4864a042dcf1
            else:
                self.p__9e1e1b497c3e48fbb23b4864a042dcf1 = nn.Parameter(val__9e1e1b497c3e48fbb23b4864a042dcf1, requires_grad=True)
        val_aae63f3179644e649f8551c80bd5e0be = init_data.get("aae63f3179644e649f8551c80bd5e0be")
        if val_aae63f3179644e649f8551c80bd5e0be is not None:
            if hasattr(val_aae63f3179644e649f8551c80bd5e0be, "_data_tensor") and val_aae63f3179644e649f8551c80bd5e0be._data_tensor is not None:
                val_aae63f3179644e649f8551c80bd5e0be = val_aae63f3179644e649f8551c80bd5e0be._data_tensor
            elif hasattr(val_aae63f3179644e649f8551c80bd5e0be, "values") and not callable(val_aae63f3179644e649f8551c80bd5e0be.values):
                val_aae63f3179644e649f8551c80bd5e0be = val_aae63f3179644e649f8551c80bd5e0be.values
            if isinstance(val_aae63f3179644e649f8551c80bd5e0be, nn.Parameter):
                self.p_aae63f3179644e649f8551c80bd5e0be = val_aae63f3179644e649f8551c80bd5e0be
            else:
                self.p_aae63f3179644e649f8551c80bd5e0be = nn.Parameter(val_aae63f3179644e649f8551c80bd5e0be, requires_grad=True)
        val_b6d980ece04d45ad88216a0f49337b97 = init_data.get("b6d980ece04d45ad88216a0f49337b97")
        if val_b6d980ece04d45ad88216a0f49337b97 is not None:
            if hasattr(val_b6d980ece04d45ad88216a0f49337b97, "_data_tensor") and val_b6d980ece04d45ad88216a0f49337b97._data_tensor is not None:
                val_b6d980ece04d45ad88216a0f49337b97 = val_b6d980ece04d45ad88216a0f49337b97._data_tensor
            elif hasattr(val_b6d980ece04d45ad88216a0f49337b97, "values") and not callable(val_b6d980ece04d45ad88216a0f49337b97.values):
                val_b6d980ece04d45ad88216a0f49337b97 = val_b6d980ece04d45ad88216a0f49337b97.values
            if isinstance(val_b6d980ece04d45ad88216a0f49337b97, nn.Parameter):
                self.p_b6d980ece04d45ad88216a0f49337b97 = val_b6d980ece04d45ad88216a0f49337b97
            else:
                self.p_b6d980ece04d45ad88216a0f49337b97 = nn.Parameter(val_b6d980ece04d45ad88216a0f49337b97, requires_grad=True)
        val__64f8862eb8a94b17bcf8c0b9ae3e61cd = init_data.get("_64f8862eb8a94b17bcf8c0b9ae3e61cd")
        if val__64f8862eb8a94b17bcf8c0b9ae3e61cd is not None:
            if hasattr(val__64f8862eb8a94b17bcf8c0b9ae3e61cd, "_data_tensor") and val__64f8862eb8a94b17bcf8c0b9ae3e61cd._data_tensor is not None:
                val__64f8862eb8a94b17bcf8c0b9ae3e61cd = val__64f8862eb8a94b17bcf8c0b9ae3e61cd._data_tensor
            elif hasattr(val__64f8862eb8a94b17bcf8c0b9ae3e61cd, "values") and not callable(val__64f8862eb8a94b17bcf8c0b9ae3e61cd.values):
                val__64f8862eb8a94b17bcf8c0b9ae3e61cd = val__64f8862eb8a94b17bcf8c0b9ae3e61cd.values
            if isinstance(val__64f8862eb8a94b17bcf8c0b9ae3e61cd, nn.Parameter):
                self.p__64f8862eb8a94b17bcf8c0b9ae3e61cd = val__64f8862eb8a94b17bcf8c0b9ae3e61cd
            else:
                self.p__64f8862eb8a94b17bcf8c0b9ae3e61cd = nn.Parameter(val__64f8862eb8a94b17bcf8c0b9ae3e61cd, requires_grad=True)
        val__10f43fabf092459ca4c3d8f87fafe1f4 = init_data.get("_10f43fabf092459ca4c3d8f87fafe1f4")
        if val__10f43fabf092459ca4c3d8f87fafe1f4 is not None:
            if hasattr(val__10f43fabf092459ca4c3d8f87fafe1f4, "_data_tensor") and val__10f43fabf092459ca4c3d8f87fafe1f4._data_tensor is not None:
                val__10f43fabf092459ca4c3d8f87fafe1f4 = val__10f43fabf092459ca4c3d8f87fafe1f4._data_tensor
            elif hasattr(val__10f43fabf092459ca4c3d8f87fafe1f4, "values") and not callable(val__10f43fabf092459ca4c3d8f87fafe1f4.values):
                val__10f43fabf092459ca4c3d8f87fafe1f4 = val__10f43fabf092459ca4c3d8f87fafe1f4.values
            if isinstance(val__10f43fabf092459ca4c3d8f87fafe1f4, nn.Parameter):
                self.p__10f43fabf092459ca4c3d8f87fafe1f4 = val__10f43fabf092459ca4c3d8f87fafe1f4
            else:
                self.p__10f43fabf092459ca4c3d8f87fafe1f4 = nn.Parameter(val__10f43fabf092459ca4c3d8f87fafe1f4, requires_grad=True)
        self.apply(self._init_weights)

    def forward(self, x=None, *args, **kwargs):
        # result = solid_init_func(cls, *args, **kwargs)
        df_0 = self.p_df_0
        df_2 = (self.p_df_0 if self.p_df_0.ndim > 1 else self.p_df_0.view(-1, 1))[:, [0,1,2,3]]
        _7ee45277bdb047a188ce00e53fee8616 = self.p__7ee45277bdb047a188ce00e53fee8616
        df_3 = (self.p__7ee45277bdb047a188ce00e53fee8616 if self.p__7ee45277bdb047a188ce00e53fee8616.ndim > 1 else self.p__7ee45277bdb047a188ce00e53fee8616.view(-1, 1))[:, [0,1,2,3]]
        df_4 = torch.transpose(df_3, 0, 1)
        df_5 = torch.matmul(df_2, df_4)
        b07a35f7b90245e1ba96213f95cab856 = self.p_b07a35f7b90245e1ba96213f95cab856
        df_6 = (df_5 if df_5.ndim > 1 else df_5.view(-1, 1))[:, []]
        df_7 = (self.p_b07a35f7b90245e1ba96213f95cab856 if self.p_b07a35f7b90245e1ba96213f95cab856.ndim > 1 else self.p_b07a35f7b90245e1ba96213f95cab856.view(-1, 1))[:, []]
        df_8 = pp.merge_tensors(df_5, self.p_b07a35f7b90245e1ba96213f95cab856, df_6, df_7, how='inner')
        df_9 = (df_8 if df_8.ndim > 1 else df_8.view(-1, 1))[:, [0,1,2,3]]
        df_10 = (df_8 if df_8.ndim > 1 else df_8.view(-1, 1))[:, [4]]
        df_11 = torch.squeeze(df_10, 1)
        df_12 = torch.add(df_9, df_11)
        _tensors_df_13 = [(x if x.ndim > 1 else x.view(-1, 1)) for x in [df_12]]
        _max_size_df_13 = max(x.size(0) for x in _tensors_df_13)
        _tensors_df_13 = [x.expand(_max_size_df_13, -1) if x.size(0) == 1 else x for x in _tensors_df_13]
        df_13 = torch.cat(_tensors_df_13, dim=1)
        df_1 = self.p_df_1
        df_14 = (self.p_df_1 if self.p_df_1.ndim > 1 else self.p_df_1.view(-1, 1))[:, [0]]
        df_15 = torch.squeeze(df_14, 1)
        loss_16 = torch.nn.functional.cross_entropy(df_12, df_15)
        _tensors_df_18 = [(x if x.ndim > 1 else x.view(-1, 1)) for x in [loss_16]]
        _max_size_df_18 = max(x.size(0) for x in _tensors_df_18)
        _tensors_df_18 = [x.expand(_max_size_df_18, -1) if x.size(0) == 1 else x for x in _tensors_df_18]
        df_18 = torch.cat(_tensors_df_18, dim=1)
        return df_13, df_18

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)ERROR executing script:
Traceback (most recent call last):
  File "<string>", line 323, in execute_script
  File "C:\Users\Filo\Desktop\Projects\git\ursinasql\ursina_dev\tests\..\ursina_torch\training.py", line 255, in fit
    self._train_loop(None, None)
  File "C:\Users\Filo\Desktop\Projects\git\ursinasql\ursina_dev\tests\..\ursina_torch\training.py", line 183, in _train_loop
    outputs = model(None)
              ^^^^^^^^^^^
  File "C:\Users\Filo\anaconda3\envs\triton_env\Lib\site-packages\torch\nn\modules\module.py", line 1739, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "C:\Users\Filo\anaconda3\envs\triton_env\Lib\site-packages\torch\nn\modules\module.py", line 1750, in _call_impl
    return forward_call(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<string>", line 358, in forward
RuntimeError: The size of tensor a (4) must match the size of tensor b (120) at non-singleton dimension 1
Traceback (most recent call last):
  File "C:\Users\Filo\Desktop\Projects\git\ursinasql\ursina_dev\tests\..\ursina_sql\executor.py", line 461, in execute
    result_locals = exec_globals['execute_script'](full_context)
                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<string>", line 329, in execute_script
  File "<string>", line 323, in execute_script
  File "C:\Users\Filo\Desktop\Projects\git\ursinasql\ursina_dev\tests\..\ursina_torch\training.py", line 255, in fit
    self._train_loop(None, None)
  File "C:\Users\Filo\Desktop\Projects\git\ursinasql\ursina_dev\tests\..\ursina_torch\training.py", line 183, in _train_loop
    outputs = model(None)
              ^^^^^^^^^^^
  File "C:\Users\Filo\anaconda3\envs\triton_env\Lib\site-packages\torch\nn\modules\module.py", line 1739, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "C:\Users\Filo\anaconda3\envs\triton_env\Lib\site-packages\torch\nn\modules\module.py", line 1750, in _call_impl
    return forward_call(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<string>", line 358, in forward
RuntimeError: The size of tensor a (4) must match the size of tensor b (120) at non-singleton dimension 1