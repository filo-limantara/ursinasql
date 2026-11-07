import torch
import torch.nn as nn
import torch.nn.functional as F
from ursina_torch import TrainingSpec, BaseEstimator, BaseClassifier, BaseRegressor, BaseTransformer, BaseClusterer, BaseMetaEstimator
import ursina_torch as pp
import ursina_sql.ops as _ops
import ursina_sql.embeddings as _emb




class GeneratedModel(BaseClassifier, nn.Module):
    def __init__(self, training_spec=None, init_data=None, **kwargs):
        if init_data is None: init_data = {}
        pass
        nn.Module.__init__(self)
        # Initialize mixins if present
        for base in GeneratedModel.__bases__:
            if base.__name__ != 'Module':
                base.__init__(self, training_spec=training_spec, **kwargs)
        val_df_0 = init_data['df_0']
        if isinstance(val_df_0, nn.Parameter):
            self.p_df_0 = val_df_0
        else:
            self.p_df_0 = nn.Parameter(val_df_0, requires_grad=False)
        self.p_df_0.requires_grad = False
        self.p_w = nn.Parameter(torch.randn((4, 3), dtype=torch.float32), requires_grad=True)
        self.p_b = nn.Parameter(torch.randn((3,), dtype=torch.float32), requires_grad=True)
        val__1b4e02ee197b4328b0a69330b80e4875 = init_data.get('_1b4e02ee197b4328b0a69330b80e4875')
        if val__1b4e02ee197b4328b0a69330b80e4875 is not None:
            if isinstance(val__1b4e02ee197b4328b0a69330b80e4875, nn.Parameter):
                self.p__1b4e02ee197b4328b0a69330b80e4875 = val__1b4e02ee197b4328b0a69330b80e4875
            else:
                self.p__1b4e02ee197b4328b0a69330b80e4875 = nn.Parameter(val__1b4e02ee197b4328b0a69330b80e4875, requires_grad=True)
        val__6856d7920a57419aa10194cb2f4ce538 = init_data.get('_6856d7920a57419aa10194cb2f4ce538')
        if val__6856d7920a57419aa10194cb2f4ce538 is not None:
            if isinstance(val__6856d7920a57419aa10194cb2f4ce538, nn.Parameter):
                self.p__6856d7920a57419aa10194cb2f4ce538 = val__6856d7920a57419aa10194cb2f4ce538
            else:
                self.p__6856d7920a57419aa10194cb2f4ce538 = nn.Parameter(val__6856d7920a57419aa10194cb2f4ce538, requires_grad=True)
        val__58bc7bd932c348e6ab37787444ac4cdd = init_data.get('_58bc7bd932c348e6ab37787444ac4cdd')
        if val__58bc7bd932c348e6ab37787444ac4cdd is not None:
            if isinstance(val__58bc7bd932c348e6ab37787444ac4cdd, nn.Parameter):
                self.p__58bc7bd932c348e6ab37787444ac4cdd = val__58bc7bd932c348e6ab37787444ac4cdd
            else:
                self.p__58bc7bd932c348e6ab37787444ac4cdd = nn.Parameter(val__58bc7bd932c348e6ab37787444ac4cdd, requires_grad=True)
        val__70304a068de74365a3651da856a88945 = init_data.get('_70304a068de74365a3651da856a88945')
        if val__70304a068de74365a3651da856a88945 is not None:
            if isinstance(val__70304a068de74365a3651da856a88945, nn.Parameter):
                self.p__70304a068de74365a3651da856a88945 = val__70304a068de74365a3651da856a88945
            else:
                self.p__70304a068de74365a3651da856a88945 = nn.Parameter(val__70304a068de74365a3651da856a88945, requires_grad=True)
        val__8b3e2acc663b43c499f26a303bd11a54 = init_data.get('_8b3e2acc663b43c499f26a303bd11a54')
        if val__8b3e2acc663b43c499f26a303bd11a54 is not None:
            if isinstance(val__8b3e2acc663b43c499f26a303bd11a54, nn.Parameter):
                self.p__8b3e2acc663b43c499f26a303bd11a54 = val__8b3e2acc663b43c499f26a303bd11a54
            else:
                self.p__8b3e2acc663b43c499f26a303bd11a54 = nn.Parameter(val__8b3e2acc663b43c499f26a303bd11a54, requires_grad=True)
        val_ce4952702c0044e79ffeefa3e5f524f6 = init_data.get('ce4952702c0044e79ffeefa3e5f524f6')
        if val_ce4952702c0044e79ffeefa3e5f524f6 is not None:
            if isinstance(val_ce4952702c0044e79ffeefa3e5f524f6, nn.Parameter):
                self.p_ce4952702c0044e79ffeefa3e5f524f6 = val_ce4952702c0044e79ffeefa3e5f524f6
            else:
                self.p_ce4952702c0044e79ffeefa3e5f524f6 = nn.Parameter(val_ce4952702c0044e79ffeefa3e5f524f6, requires_grad=True)
        val__6fafd3fcf60846fc854fb7a17569b48a = init_data.get('_6fafd3fcf60846fc854fb7a17569b48a')
        if val__6fafd3fcf60846fc854fb7a17569b48a is not None:
            if isinstance(val__6fafd3fcf60846fc854fb7a17569b48a, nn.Parameter):
                self.p__6fafd3fcf60846fc854fb7a17569b48a = val__6fafd3fcf60846fc854fb7a17569b48a
            else:
                self.p__6fafd3fcf60846fc854fb7a17569b48a = nn.Parameter(val__6fafd3fcf60846fc854fb7a17569b48a, requires_grad=True)
        val__67fdc1a4496441fd9677a6a7696365d9 = init_data.get('_67fdc1a4496441fd9677a6a7696365d9')
        if val__67fdc1a4496441fd9677a6a7696365d9 is not None:
            if isinstance(val__67fdc1a4496441fd9677a6a7696365d9, nn.Parameter):
                self.p__67fdc1a4496441fd9677a6a7696365d9 = val__67fdc1a4496441fd9677a6a7696365d9
            else:
                self.p__67fdc1a4496441fd9677a6a7696365d9 = nn.Parameter(val__67fdc1a4496441fd9677a6a7696365d9, requires_grad=True)
        val__05d911df57824cac847c5ec96fa01571 = init_data.get('_05d911df57824cac847c5ec96fa01571')
        if val__05d911df57824cac847c5ec96fa01571 is not None:
            if isinstance(val__05d911df57824cac847c5ec96fa01571, nn.Parameter):
                self.p__05d911df57824cac847c5ec96fa01571 = val__05d911df57824cac847c5ec96fa01571
            else:
                self.p__05d911df57824cac847c5ec96fa01571 = nn.Parameter(val__05d911df57824cac847c5ec96fa01571, requires_grad=True)
        val__5a6b8210ac03465a8b836735e17b76c8 = init_data.get('_5a6b8210ac03465a8b836735e17b76c8')
        if val__5a6b8210ac03465a8b836735e17b76c8 is not None:
            if isinstance(val__5a6b8210ac03465a8b836735e17b76c8, nn.Parameter):
                self.p__5a6b8210ac03465a8b836735e17b76c8 = val__5a6b8210ac03465a8b836735e17b76c8
            else:
                self.p__5a6b8210ac03465a8b836735e17b76c8 = nn.Parameter(val__5a6b8210ac03465a8b836735e17b76c8, requires_grad=True)
        val__29cf9d93d95d4de4b90fa84be1054bd1 = init_data.get('_29cf9d93d95d4de4b90fa84be1054bd1')
        if val__29cf9d93d95d4de4b90fa84be1054bd1 is not None:
            if isinstance(val__29cf9d93d95d4de4b90fa84be1054bd1, nn.Parameter):
                self.p__29cf9d93d95d4de4b90fa84be1054bd1 = val__29cf9d93d95d4de4b90fa84be1054bd1
            else:
                self.p__29cf9d93d95d4de4b90fa84be1054bd1 = nn.Parameter(val__29cf9d93d95d4de4b90fa84be1054bd1, requires_grad=True)
        val__7fcd33d15c4a4320a769db078346cdd0 = init_data.get('_7fcd33d15c4a4320a769db078346cdd0')
        if val__7fcd33d15c4a4320a769db078346cdd0 is not None:
            if isinstance(val__7fcd33d15c4a4320a769db078346cdd0, nn.Parameter):
                self.p__7fcd33d15c4a4320a769db078346cdd0 = val__7fcd33d15c4a4320a769db078346cdd0
            else:
                self.p__7fcd33d15c4a4320a769db078346cdd0 = nn.Parameter(val__7fcd33d15c4a4320a769db078346cdd0, requires_grad=True)
        val__5a4dade54180465884d9f51739225645 = init_data.get('_5a4dade54180465884d9f51739225645')
        if val__5a4dade54180465884d9f51739225645 is not None:
            if isinstance(val__5a4dade54180465884d9f51739225645, nn.Parameter):
                self.p__5a4dade54180465884d9f51739225645 = val__5a4dade54180465884d9f51739225645
            else:
                self.p__5a4dade54180465884d9f51739225645 = nn.Parameter(val__5a4dade54180465884d9f51739225645, requires_grad=True)
        val__40df1dec92f34ccfafd90cf5cf242e2b = init_data.get('_40df1dec92f34ccfafd90cf5cf242e2b')
        if val__40df1dec92f34ccfafd90cf5cf242e2b is not None:
            if isinstance(val__40df1dec92f34ccfafd90cf5cf242e2b, nn.Parameter):
                self.p__40df1dec92f34ccfafd90cf5cf242e2b = val__40df1dec92f34ccfafd90cf5cf242e2b
            else:
                self.p__40df1dec92f34ccfafd90cf5cf242e2b = nn.Parameter(val__40df1dec92f34ccfafd90cf5cf242e2b, requires_grad=True)
        val__5d31d0bcc63c458281f7b59fa9e34e1e = init_data.get('_5d31d0bcc63c458281f7b59fa9e34e1e')
        if val__5d31d0bcc63c458281f7b59fa9e34e1e is not None:
            if isinstance(val__5d31d0bcc63c458281f7b59fa9e34e1e, nn.Parameter):
                self.p__5d31d0bcc63c458281f7b59fa9e34e1e = val__5d31d0bcc63c458281f7b59fa9e34e1e
            else:
                self.p__5d31d0bcc63c458281f7b59fa9e34e1e = nn.Parameter(val__5d31d0bcc63c458281f7b59fa9e34e1e, requires_grad=True)
        val_e35e2d1ea44f4414ac8b7853a2f8e9b5 = init_data.get('e35e2d1ea44f4414ac8b7853a2f8e9b5')
        if val_e35e2d1ea44f4414ac8b7853a2f8e9b5 is not None:
            if isinstance(val_e35e2d1ea44f4414ac8b7853a2f8e9b5, nn.Parameter):
                self.p_e35e2d1ea44f4414ac8b7853a2f8e9b5 = val_e35e2d1ea44f4414ac8b7853a2f8e9b5
            else:
                self.p_e35e2d1ea44f4414ac8b7853a2f8e9b5 = nn.Parameter(val_e35e2d1ea44f4414ac8b7853a2f8e9b5, requires_grad=True)
        self.apply(self._init_weights)

    def forward(self, x):
        # result = solid_init_func(cls, *args, **kwargs)
        df_0 = self.p_df_0
        df_9 = (self.p_df_0 if self.p_df_0.ndim > 1 else self.p_df_0.view(-1, 1))[:, [4]]
        df_10 = torch.squeeze(df_9, 1)
        return df_10

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)