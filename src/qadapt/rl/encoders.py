"""Independent backbone choices where the paper does not give layer specifications."""
import torch
from torch import nn

class ResidualBlock(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.ReLU(),nn.Conv2d(width,width,3,padding=1))
    def forward(self,x):return torch.relu(x+self.layers(x))

class NatureResNet(nn.Sequential):
    """Paper's 'Nature CNN' described as ResNet-style; our explicit residual design."""
    output_dim=64*4*4
    def __init__(self,channels):
        super().__init__(nn.Conv2d(channels,32,3,padding=1),nn.ReLU(),ResidualBlock(32),
            nn.AvgPool2d(2),nn.Conv2d(32,64,3,padding=1),nn.ReLU(),ResidualBlock(64),
            nn.AvgPool2d(2),ResidualBlock(64),nn.AdaptiveAvgPool2d((4,4)),nn.Flatten())

class PatchTransformer(nn.Module):
    """Sixteen image patch tokens, learned positions, two vanilla encoder layers."""
    output_dim=64
    def __init__(self,channels):
        super().__init__()
        self.patch=nn.Conv2d(channels,64,kernel_size=4,stride=4)
        self.grid=nn.AdaptiveAvgPool2d((4,4))
        self.position=nn.Parameter(torch.zeros(1,16,64))
        nn.init.normal_(self.position,std=.02)
        layer=nn.TransformerEncoderLayer(d_model=64,nhead=4,dim_feedforward=128,
            dropout=0.,activation='gelu',batch_first=True,norm_first=False)
        self.layers=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(64)
    def forward(self,x):
        if min(x.shape[-2:])<4:raise ValueError('Transformer images must be at least 4 pixels wide')
        tokens=self.grid(self.patch(x)).flatten(2).transpose(1,2)
        return self.norm(self.layers(tokens+self.position).mean(dim=1))
