import torch
import torch.nn as nn
import torch.nn.functional as F
import ursina_torch as pp
from ursina_torch.ssa import TrainingSpec



class IrisModel(nn.Module):
    def __init__(self, training_spec=None, init_data=None, **kwargs):
        init_data = init_data or {}
        if training_spec is None:
            training_spec = TrainingSpec(optimizer='adam', lr=0.05, epochs=20, batch_size=10, criterion='cross_entropy', weight_decay=0.0, accelerator='auto', devices=1, strategy='auto', compile_backend='inductor', compile_mode='reduce-overhead', strict_compile=True)
        nn.Module.__init__(self)
        # Initialize mixins if present
        for base in IrisModel.__bases__:
            if base.__name__ != 'Module':
                base.__init__(self, training_spec=training_spec, **kwargs)
        self.p__9b686d65f0cb4ce79872e2f2177430a9 = nn.Parameter(torch.randn((4, 3), dtype=torch.float32), requires_grad=True)
        self.p__29be80ef92ba4262a004fa09c1cbc33b = nn.Parameter(torch.randn((3,), dtype=torch.float32), requires_grad=True)
        self.apply(self._init_weights)

    def forward(self, x):
        # c_5 = (pp.concat([t_0['sl'], t_0['sw'], t_0['pl'], t_0['pw']], axis=1).dot(p_W_1) + p_b_2)
        be9b60627b35465290a37fb481a25c02 = self.iris[:, [0]]
        _6deb83624b6c4cf291a7c4b969f8d373 = self.iris[:, [1]]
        b0026434d9534dc895634322a16c8ecc = self.iris[:, [2]]
        _9b7fe6838bbe40a7864f40dff6cfb856 = self.iris[:, [3]]
        _c_objs__78b060edfb654911a29c204823b92cc7 = [x if x.ndim > 1 else x.view(1,-1) for x in [be9b60627b35465290a37fb481a25c02, _6deb83624b6c4cf291a7c4b969f8d373, b0026434d9534dc895634322a16c8ecc, _9b7fe6838bbe40a7864f40dff6cfb856]]
        _max_b__78b060edfb654911a29c204823b92cc7 = max([x.shape[0] for x in _c_objs__78b060edfb654911a29c204823b92cc7])
        _78b060edfb654911a29c204823b92cc7 = torch.cat([x.expand(_max_b__78b060edfb654911a29c204823b92cc7, -1) for x in _c_objs__78b060edfb654911a29c204823b92cc7], dim=1)
        _3e47c59a9ff1419e9dcb48dd6d3bada3 = torch.matmul(_78b060edfb654911a29c204823b92cc7, self.p__9b686d65f0cb4ce79872e2f2177430a9)
        _8e933c9f7a914bf8bc7956c88c5bcd5b = torch.add(_3e47c59a9ff1419e9dcb48dd6d3bada3, self.p__29be80ef92ba4262a004fa09c1cbc33b)
        
        # c_6 = t_0['target']
        d14025f553d545848b4fd7849fadaea8 = self.iris[:, [4]]
        
        # res_7 = pp.concat([c_3, c_4, c_5, c_6], axis=1)
        _c_objs__2b217713865d413b92c1860239b6467a = [x if x.ndim > 1 else x.view(1,-1) for x in [self.p__9b686d65f0cb4ce79872e2f2177430a9, self.p__29be80ef92ba4262a004fa09c1cbc33b, _8e933c9f7a914bf8bc7956c88c5bcd5b, d14025f553d545848b4fd7849fadaea8]]
        _max_b__2b217713865d413b92c1860239b6467a = max([x.shape[0] for x in _c_objs__2b217713865d413b92c1860239b6467a])
        _2b217713865d413b92c1860239b6467a = torch.cat([x.expand(_max_b__2b217713865d413b92c1860239b6467a, -1) for x in _c_objs__2b217713865d413b92c1860239b6467a], dim=1)
        
        # res_10 = pp.concat([c_9], axis=1)
        _c_objs__2c23b6f4b105456cb15d4e4fc6f18104 = [x if x.ndim > 1 else x.view(1,-1) for x in [_2b217713865d413b92c1860239b6467a]]
        _max_b__2c23b6f4b105456cb15d4e4fc6f18104 = max([x.shape[0] for x in _c_objs__2c23b6f4b105456cb15d4e4fc6f18104])
        _2c23b6f4b105456cb15d4e4fc6f18104 = torch.cat([x.expand(_max_b__2c23b6f4b105456cb15d4e4fc6f18104, -1) for x in _c_objs__2c23b6f4b105456cb15d4e4fc6f18104], dim=1)
        return _2c23b6f4b105456cb15d4e4fc6f18104

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)