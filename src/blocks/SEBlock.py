import torch
import torch.nn as nn
import torch.nn.functional as F

class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        """
        Args:
            in_channels: 输入特征图的通道数
            reduction: 通道压缩比率（默认16）
        """
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # 全局平均池化 (Squeeze)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),  # 降维
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),  # 升维 (Excitation)
            nn.Sigmoid()  # 权重归一化到[0,1]
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        # Squeeze: 全局平均池化 (B,C,H,W) -> (B,C,1,1)
        y = self.avg_pool(x).view(b, c)
        # Excitation: 全连接层生成通道权重 (B,C) -> (B,C)
        y = self.fc(y).view(b, c, 1, 1)
        # 加权特征图
        return x * y.expand_as(x)