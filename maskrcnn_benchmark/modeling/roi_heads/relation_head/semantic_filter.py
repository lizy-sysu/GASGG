import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticConsistency(nn.Module):
    def __init__(self, num_obj_cls, num_rel_cls, embed_dim=300):
        super().__init__()

        # 实体 embedding（可加载 GloVe）
        self.obj_embed = nn.Embedding(num_obj_cls, embed_dim)

        # 关系 embedding
        self.rel_embed = nn.Embedding(num_rel_cls, embed_dim)

        # 可选：归一化
        nn.init.xavier_uniform_(self.obj_embed.weight)
        nn.init.xavier_uniform_(self.rel_embed.weight)

    def forward(self, subj_cls, obj_cls, rel_logits):
        """
        subj_cls: (N_pair,)
        obj_cls:  (N_pair,)
        rel_logits: (N_pair, N_rel)
        """

        # 获取 embedding
        e_h = self.obj_embed(subj_cls)   # (N, D)
        e_t = self.obj_embed(obj_cls)    # (N, D)
        e_r = self.rel_embed.weight      # (N_rel, D)

        # 实体联合表示
        e_pair = e_h + e_t               # (N, D)

        # cosine similarity
        e_pair = F.normalize(e_pair, dim=-1)
        e_r = F.normalize(e_r, dim=-1)

        # 计算所有关系评分
        # (N, D) x (D, N_rel) → (N, N_rel)
        scores = torch.matmul(e_pair, e_r.t())

        return scores