import torch
import torch.nn as nn
import sys

class sSE_base(nn.Module):
    def __init__(self, in_features:int, scale_act:any = nn.Sigmoid())->None:
        super().__init__()
        self.scale_act = scale_act
        self.conv = self.set_layer(in_features)
    
    def set_layer(self, in_features:int):
        raise NotImplementedError

    def forward(self, x:torch.Tensor)->torch.Tensor:
        return self.scale_act(self.conv(x))*x

class sSE1d(sSE_base):
    def set_layer(self, in_features:int):
        return nn.Conv1d(in_features, 1, 1)

class sSE2d(sSE_base):
    def set_layer(self, in_features:int):
        return nn.Conv2d(in_features, 1, 1)

class sSE3d(sSE_base):
    def set_layer(self, in_features:int):
        return nn.Conv3d(in_features, 1, 1)