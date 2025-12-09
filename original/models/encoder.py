# original/models/encoder.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.transformer import TransformerEncoder

# 导入刚才修改后的 PSDNorm1d
try:
    from .psdnorm import PSDNorm1d
except ImportError:
    print("WARNING: Could not import PSDNorm1d. Ensure psdnorm.py is in the same directory.")
    PSDNorm1d = nn.BatchNorm1d  # Fallback


class Encoder(nn.Module):
    def __init__(self, params):
        super(Encoder, self).__init__()
        self.params = params

        # [MODIFIED] 获取可能存在的 external_centers
        external_centers = getattr(params, 'external_centers', None)

        # [MODIFIED] 传入 EpochEncoder
        self.epoch_encoder = EpochEncoder(self.params, external_centers=external_centers)

        self.seq_encoder = TransformerEncoder(
            seq_length=20,
            num_layers=1,
            num_heads=8,
            hidden_dim=512,
            mlp_dim=512,
            dropout=self.params.dropout,
            attention_dropout=self.params.dropout,
        )
        self.fc_mu = nn.Linear(512, 512)

    def forward(self, x):
        bz = x.shape[0]

        # x: (B, 20, 2, 3000)
        x = x.view(bz * 20, 2, 3000)
        x = self.epoch_encoder(x)  # (B*20, 512)
        x_epoch = x.view(bz, 20, -1)  # (B, 20, 512)

        x_seq = self.seq_encoder(x_epoch)  # (B, 20, 512)
        mu = self.fc_mu(x_seq)  # (B, 20, 512)
        return mu


class EpochEncoder(nn.Module):
    def __init__(self, params, external_centers=None):
        super(EpochEncoder, self).__init__()

        # --- Block 1: 使用 PSDNorm (F=5) ---
        self.conv1 = nn.Conv1d(2, 64, kernel_size=49, stride=6, bias=False, padding=24)

        # [MODIFIED] 实例化 PSDNorm1d 时传入 external_centers
        # 注意：centers 的 shape[1] 必须是 64 (num_channels)
        self.norm1 = PSDNorm1d(num_channels=64, F_len=5, momentum=1e-2, external_centers=external_centers)

        self.pool1 = nn.MaxPool1d(kernel_size=9, stride=2, padding=4)
        self.drop1 = nn.Dropout(params.dropout)

        # --- Block 2: 换回 BatchNorm1d (或按需加 PSDNorm) ---
        self.conv2 = nn.Conv1d(64, 128, kernel_size=9, stride=1, bias=False, padding=4)
        # 这里示例只在第一层做对齐，其他层用 BN
        self.norm2 = nn.BatchNorm1d(128)
        self.pool2 = nn.MaxPool1d(kernel_size=9, stride=2, padding=4)

        # --- Block 3 ---
        self.conv3 = nn.Conv1d(128, 256, kernel_size=9, stride=1, bias=False, padding=4)
        self.norm3 = nn.BatchNorm1d(256)
        self.pool3 = nn.MaxPool1d(kernel_size=9, stride=2, padding=4)

        # --- Block 4 ---
        self.conv4 = nn.Conv1d(256, 512, kernel_size=9, stride=1, bias=False, padding=4)
        self.norm4 = nn.BatchNorm1d(512)
        self.pool4 = nn.MaxPool1d(kernel_size=9, stride=2, padding=4)

        self.avg = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor):
        # Block 1 (Conv -> GELU -> PSD)
        x = self.conv1(x)
        x = F.gelu(x)
        x = self.norm1(x)  # 频谱结构对齐 (若有 external_centers 则对齐到 μ_k)
        x = self.pool1(x)
        x = self.drop1(x)

        # Block 2
        x = self.conv2(x)
        x = self.norm2(x)
        x = F.gelu(x)
        x = self.pool2(x)

        # Block 3
        x = self.conv3(x)
        x = self.norm3(x)
        x = F.gelu(x)
        x = self.pool3(x)

        # Block 4
        x = self.conv4(x)
        x = self.norm4(x)
        x = F.gelu(x)
        x = self.pool4(x)

        x = self.avg(x).squeeze()
        return x