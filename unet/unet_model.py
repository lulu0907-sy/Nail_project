""" Full assembly of the parts to form the complete network """

from .unet_parts import *
import torch
from torch.utils.checkpoint import checkpoint


class UNet(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=False):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear
        self.checkpointing = False  # 新增标志位记录是否启用checkpointing

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        if self.checkpointing:
            # 启用checkpointing时的前向传播
            x1 = self.inc(x)
            x2 = self.down1(x1)
            x3 = self.down2(x2)
            x4 = self.down3(x3)
            x5 = self.down4(x4)
            x = self.up1(x5, x4)
            x = self.up2(x, x3)
            x = self.up3(x, x2)
            x = self.up4(x, x1)
            logits = self.outc(x)
        else:
            # 普通前向传播
            x1 = self.inc(x)
            x2 = self.down1(x1)
            x3 = self.down2(x2)
            x4 = self.down3(x3)
            x5 = self.down4(x4)
            x = self.up1(x5, x4)
            x = self.up2(x, x3)
            x = self.up3(x, x2)
            x = self.up4(x, x1)
            logits = self.outc(x)
        return logits

    def use_checkpointing(self):
        """启用checkpointing以减少内存占用"""
        # 为单输入模块创建checkpoint包装
        self.inc = lambda x: checkpoint(self.inc, x)
        self.down1 = lambda x: checkpoint(self.down1, x)
        self.down2 = lambda x: checkpoint(self.down2, x)
        self.down3 = lambda x: checkpoint(self.down3, x)
        self.down4 = lambda x: checkpoint(self.down4, x)
        self.outc = lambda x: checkpoint(self.outc, x)

        # 为需要跳跃连接的模块创建checkpoint包装（多输入）
        self.up1 = lambda x, skip_x: checkpoint(self.up1, x, skip_x)
        self.up2 = lambda x, skip_x: checkpoint(self.up2, x, skip_x)
        self.up3 = lambda x, skip_x: checkpoint(self.up3, x, skip_x)
        self.up4 = lambda x, skip_x: checkpoint(self.up4, x, skip_x)

        self.checkpointing = True  # 更新标志位