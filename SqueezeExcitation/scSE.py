import torch
import torch.nn as nn
from SqueezeExcitation.cSE import cSE1d, cSE2d, cSE3d
from SqueezeExcitation.sSE import sSE1d, sSE2d, sSE3d

class scSE1d(nn.Module):
    def __init__(self, in_features:int, clatent_dim:int = None, cact:any = nn.ReLU(), cscale_act = nn.Sigmoid(), sscale_act = nn.Sigmoid())->None:
        super().__init__()
        self.sse = sSE1d(in_features, sscale_act)
        self.cse = cSE1d(in_features, clatent_dim, cact, cscale_act)
    
    def forward(self, x:torch.Tensor)->torch.Tensor:
        return self.sse(x) + self.cse(x)

class scSE2d(nn.Module):
    def __init__(self, in_features:int, clatent_dim:int = None, cact:any = nn.ReLU(), cscale_act = nn.Sigmoid(), sscale_act = nn.Sigmoid())->None:
        super().__init__()
        self.sse = sSE2d(in_features, sscale_act)
        self.cse = cSE2d(in_features, clatent_dim, cact, cscale_act)
    
    def forward(self, x:torch.Tensor)->torch.Tensor:
        return self.sse(x) + self.cse(x)

class scSE3d(nn.Module):
    def __init__(self, in_features:int, clatent_dim:int = None, cact:any = nn.ReLU(), cscale_act = nn.Sigmoid(), sscale_act = nn.Sigmoid())->None:
        super().__init__()
        self.sse = sSE3d(in_features, sscale_act)
        self.cse = cSE3d(in_features, clatent_dim, cact, cscale_act)
    
    def forward(self, x:torch.Tensor)->torch.Tensor:
        return self.sse(x) + self.cse(x)