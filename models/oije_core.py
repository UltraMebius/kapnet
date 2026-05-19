import torch
import torch.nn as nn
import copy


# 简单的 ViT Block 实现
class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim)
        )

    def forward(self, x,return_attention=False):
        #根据flag返回attention weights
        attn_out, attn_weights = self.attn(self.norm1(x),
                                           self.norm1(x),
                                           self.norm1(x),
                                           average_attn_weights = False
        )

        x = x + attn_out
        x = x + self.mlp(self.norm2(x))

        if return_attention:
            return x, attn_weights
        return x


class VisionTransformer(nn.Module):
    def __init__(self, img_size=224, patch_size=16, embed_dim=384, depth=12, num_heads=6):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, mask_indices=None, return_last_attention=False):
        # x: [B, 3, H, W]
        x = self.patch_embed(x).flatten(2).transpose(1, 2)  # [B, N, D]
        x = x + self.pos_embed

        # 如果提供了掩码索引 (Context Encoder)，则只保留可见的 Patch
        if mask_indices is not None:
            B, N, D = x.shape
            # mask_indices: [B, N_visible]
            x = torch.gather(x, 1, mask_indices.unsqueeze(-1).expand(-1, -1, D))

        for i,block in enumerate(self.blocks):
            if i == len(self.blocks) - 1 and return_last_attention:
                x, attn_weights = block(x, return_attention=True)
                return attn_weights #返回注意力使其可视化
            else:
                x = block(x)
        return self.norm(x)


class IJEPAPredictor(nn.Module):
    """
    轻量级 Predictor [cite: 128, 560]
    结构比 Encoder 更窄（embed_dim 更小）或更浅。
    """

    def __init__(self, embed_dim=384, pred_dim=192, depth=6, num_heads=4):
        super().__init__()
        self.pred_embed = nn.Linear(embed_dim, pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        self.blocks = nn.ModuleList([Block(pred_dim, num_heads) for _ in range(depth)])
        self.predictor_norm = nn.LayerNorm(pred_dim)
        self.pred_proj = nn.Linear(pred_dim, embed_dim)  # 投影回 Encoder 维度以计算 Loss

    def forward(self, x, mask_pos_embed):
        # x: Context Encoder output [B, N_context, D]
        # mask_pos_embed: 目标位置的位置编码 [B, N_target, D_pred]

        x = self.pred_embed(x)
        B, _, D = x.shape
        N_target = mask_pos_embed.shape[1]

        # 拼接 Mask Tokens
        mask_tokens = self.mask_token.expand(B, N_target, -1)
        # 将位置信息注入 Mask Tokens
        mask_tokens = mask_tokens + mask_pos_embed

        # 拼接 Context 和 Mask Tokens 进行预测
        x = torch.cat([x, mask_tokens], dim=1)

        for block in self.blocks:
            x = block(x)

        x = self.predictor_norm(x)
        # 只取 Mask 部分的预测结果
        pred_tokens = x[:, -N_target:, :]
        return self.pred_proj(pred_tokens)


class OcularIJEPA(nn.Module):
    def __init__(self):
        super().__init__()
        # 针对 16GB 显存优化，使用 ViT-Small 级别的配置
        self.context_encoder = VisionTransformer(embed_dim=384, depth=12, num_heads=6)
        self.target_encoder = copy.deepcopy(self.context_encoder)  # EMA 副本
        self.predictor = IJEPAPredictor(embed_dim=384, pred_dim=384, depth=6)

        # 冻结 Target Encoder 参数，不进行梯度更新
        for p in self.target_encoder.parameters():
            p.requires_grad = False

    def forward(self, images, context_idx, target_idx, target_pos_embed):
        # 1. Target Encoder (EMA) 计算全图特征
        with torch.no_grad():
            target_output = self.target_encoder(images)  # [B, N, D]
            # 获取目标区域的 Ground Truth 表征
            B, N, D = target_output.shape
            targets = torch.gather(target_output, 1, target_idx.unsqueeze(-1).expand(-1, -1, D))

        # 2. Context Encoder 计算上下文特征
        context_output = self.context_encoder(images, context_idx)  # [B, N_ctx, D]

        # 3. Predictor 预测目标区域
        prediction = self.predictor(context_output, target_pos_embed)

        return prediction, targets