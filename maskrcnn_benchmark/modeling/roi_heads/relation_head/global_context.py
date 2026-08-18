import torch
import torch.nn as nn
import torch.nn.functional as F

class Flattener(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)

class GlobalContextEncoding(nn.Module):
    def __init__(self, num_classes, ctx_dim):
        super().__init__()

        self.glb_avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            Flattener(),
        )

        self.multi_score_fc = nn.Linear(ctx_dim, num_classes)

    def forward(self, features):
        # features: [B, C, H, W]
        c = self.glb_avg_pool(features)          # [B, C]
        M = F.softmax(self.multi_score_fc(c), dim=1)  # [B, num_classes]
        return c, M