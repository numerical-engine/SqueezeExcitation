import torch
import torch.nn as nn

class cSE_base(nn.Module):
    def __init__(self, in_features:int, latent_dim:int = None, act:any = nn.ReLU(), scale_act = nn.Sigmoid())->None:
        super().__init__()
        if latent_dim is None: latent_dim = in_features
        self.fc1 = nn.Linear(in_features, latent_dim)
        self.act = act
        self.fc2 = nn.Linear(latent_dim, in_features)
        self.scale_act = scale_act
    
    def global_ave_pooling(self, x:torch.Tensor)->torch.Tensor:
        raise NotImplementedError
    
    def reshape(self, x:torch.Tensor)->torch.Tensor:
        raise NotImplementedError
    
    def forward(self, x:torch.Tensor)->torch.Tensor:
        s = self.global_ave_pooling(x)
        s = self.act(self.fc1(s))
        s = self.scale_act(self.fc2(s))
        s = self.reshape(s)

        return x*s

class cSE1d(cSE_base):
    def global_ave_pooling(self, x:torch.Tensor)->torch.Tensor:
        return torch.mean(x, dim = 2)
    
    def reshape(self, x:torch.Tensor)->torch.Tensor:
        return x.view(x.shape[0], x.shape[1], 1)
    

class cSE2d(cSE_base):
    def global_ave_pooling(self, x:torch.Tensor)->torch.Tensor:
        return torch.mean(x, dim = (2, 3))
    
    def reshape(self, x:torch.Tensor)->torch.Tensor:
        return x.view(x.shape[0], x.shape[1], 1, 1)

class cSE3d(cSE_base):
    def global_ave_pooling(self, x:torch.Tensor)->torch.Tensor:
        return torch.mean(x, dim = (2, 3, 4))
    
    def reshape(self, x:torch.Tensor)->torch.Tensor:
        return x.view(x.shape[0], x.shape[1], 1, 1, 1)