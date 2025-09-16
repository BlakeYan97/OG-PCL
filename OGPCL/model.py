import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


def make_init_mask(x: torch.Tensor, thresh: float = 0.00, dilate_ks: int = 3) -> torch.Tensor:  

    if x.dim() == 5:
        B,T,C,H,W = x.shape
        x_flat = x.view(B*T, C, H, W)
    else:
        x_flat = x

    m = (x_flat > thresh).float()

    if dilate_ks and dilate_ks > 1:
        pad = dilate_ks // 2
        m = F.max_pool2d(m, kernel_size=dilate_ks, stride=1, padding=pad)

    if x.dim() == 5:
        m = m.view(B, T, 1, H, W)
    return m


class OGConv2d(nn.Module):

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int] = (3,3),
        stride: Tuple[int, int] = (1,1),
        padding: Tuple[int, int] = (1,1),
        dilation: Tuple[int, int] = (1,1),
        bias: bool = False,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel_size, stride=stride,
            padding=padding, dilation=dilation, bias=bias
        )
        kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        self.register_buffer("ones_kernel", torch.ones(1, 1, kh, kw)) 
        self.kernel_area = kh * kw * in_channels

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
  
        x_masked = x * mask
        y_raw = self.conv(x_masked)

        sum_m = F.conv2d(
            mask, self.ones_kernel,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation
        ) * x.shape[1]  


        denom = torch.clamp(sum_m, min=1.0)
        y = y_raw * (self.kernel_area / denom)
        y = y * (sum_m > 0).float()

 
        m_out = (sum_m > 0).float()
        return y, m_out


class OGTDConvBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k1=(3,3), d1=(1,1),
        k2=(3,3), d2=(1,1),
        pool=(2,2)
    ):
        super().__init__()
        # same padding
        p1 = ( (d1[0]*(k1[0]-1)+1)//2, (d1[1]*(k1[1]-1)+1)//2 )
        p2 = ( (d2[0]*(k2[0]-1)+1)//2, (d2[1]*(k2[1]-1)+1)//2 )
        self.og1 = OGConv2d(in_ch, out_ch, kernel_size=k1, dilation=d1, padding=p1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.og2 = OGConv2d(out_ch, out_ch, kernel_size=k2, dilation=d2, padding=p2, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=pool)

    def forward(self, x, m):
        # x,m: (N,C,H,W), (N,1,H,W)
        x, m = self.og1(x, m)
        x = self.relu(self.bn1(x))
        x, m = self.og2(x, m)
        x = self.relu(self.bn2(x))

        x = self.pool(x)
        m = self.pool(m)
        return x, m

class TimeDistributedOGBranch(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        channels: Tuple[int,int,int] = (16,32,64),
        per_frame_feat_dim: int = 128,
        configs = None
    ):
        super().__init__()
        if configs is None:
            configs = [
                dict(k1=(3,3), d1=(1,1), k2=(3,3), d2=(1,1), pool=(2,2)),
                dict(k1=(3,3), d1=(1,1), k2=(3,3), d2=(1,1), pool=(2,2)),
                dict(k1=(3,3), d1=(1,1), k2=(3,3), d2=(1,1), pool=(2,2)),
            ]
        c1,c2,c3 = channels
        self.b1 = OGTDConvBlock(in_channels, c1, **configs[0])
        self.b2 = OGTDConvBlock(c1, c2, **configs[1])
        self.b3 = OGTDConvBlock(c2, c3, **configs[2])
        self.out_ch = c3
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.fc   = nn.Linear(self.out_ch, per_frame_feat_dim)

    def forward(self, x):
        # x: (B,T,1,H,W)
        B,T,C,H,W = x.shape
        x = x.view(B*T, C, H, W)
        m = make_init_mask(x, thresh=0.00, dilate_ks=3)  

        x, m = self.b1(x, m)
        x, m = self.b2(x, m)
        x, m = self.b3(x, m)

        x = self.pool(x).view(B*T, self.out_ch)
        x = self.fc(x)
        x = x.view(B, T, -1)  # (B,T,D)
        return x

class ParallelCNN_SingleLSTM_OG(nn.Module):
    def __init__(
        self,
        num_classes=5,
        per_branch_channels=(16,32,64),
        per_frame_feat_dim=128,
        lstm_hidden=128,
        lstm_layers=1,
        bidirectional=True,
        dropout=0.5,
        top_configs=None, front_configs=None, side_configs=None
    ):
        super().__init__()
        self.cnn_top   = TimeDistributedOGBranch(1, per_branch_channels, per_frame_feat_dim, configs=top_configs)
        self.cnn_front = TimeDistributedOGBranch(1, per_branch_channels, per_frame_feat_dim, configs=front_configs)
        self.cnn_side  = TimeDistributedOGBranch(1, per_branch_channels, per_frame_feat_dim, configs=side_configs)

        self.per_frame_total_dim = per_frame_feat_dim * 3
        self.lstm = nn.LSTM(
            input_size=self.per_frame_total_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=bidirectional
        )
        lstm_out_dim = lstm_hidden * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_out_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, top, front, side):
        f_top   = self.cnn_top(top)     # (B,T,D)
        f_front = self.cnn_front(front) # (B,T,D)
        f_side  = self.cnn_side(side)   # (B,T,D)
        fused = torch.cat([f_top, f_front, f_side], dim=-1)
        lstm_out, _ = self.lstm(fused)
        last_feat = lstm_out[:, -1, :]
        out = self.classifier(last_feat)
        return out


# ---------- quick sanity check ----------
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    B,T = 2,60
    top   = torch.randn(B,T,1,32,32)
    front = torch.randn(B,T,1,10,32)
    side  = torch.randn(B,T,1,10,32)
    model = ParallelCNN_SingleLSTM_OG(num_classes=5)
    y = model(top, front, side)
    print("out:", y.shape, "params(M):", count_parameters(model)/1e6)
