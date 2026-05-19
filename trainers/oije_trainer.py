import torch
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm
import math


class OcularTrainer:
    def __init__(self, model, train_loader, device='cuda'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.device = device
        self.optimizer = optim.AdamW(self.model.parameters(), lr=1e-4, weight_decay=0.04)
        self.scaler = torch.cuda.amp.GradScaler()  # 混合精度训练，节省显存

        # EMA 参数
        self.momentum = 0.996

    def update_ema_target_encoder(self):
        """
        I-JEPA 关键：使用 EMA 更新 Target Encoder [cite: 159, 160]
        target_param = m * target_param + (1 - m) * context_param
        """
        with torch.no_grad():
            for param_q, param_k in zip(self.model.context_encoder.parameters(),
                                        self.model.target_encoder.parameters()):
                param_k.data.mul_(self.momentum).add_((1 - self.momentum) * param_q.data)

    def generate_masks(self, batch_size, num_patches=196):
        """
        简化的 Mask 生成逻辑，实际应遵循 I-JEPA 的 Block Masking
        这里为了代码可运行性，演示随机掩码
        """
        # Context: 随机保留 50%-80%
        # Target: 随机选取 4 个 Block
        # 此处简化为随机索引，生产环境需使用 BlockSampler
        indices = torch.randperm(num_patches).to(self.device)

        # 假设保留 100 个 patch 作为 context
        context_idx = indices[:100].expand(batch_size, -1)

        # 假设预测接下来的 40 个 patch 作为 target
        target_idx = indices[100:140].expand(batch_size, -1)

        # 获取 Target 的位置编码 (用于 Predictor 条件)
        # 这里的 pos_embed 应该从模型中获取
        full_pos_embed = self.model.context_encoder.pos_embed[:, :, :]  # [1, N, D]
        target_pos_embed = full_pos_embed.expand(batch_size, -1, -1)
        target_pos_embed = torch.gather(target_pos_embed, 1, target_idx.unsqueeze(-1).expand(-1, -1, 384))

        return context_idx, target_idx, target_pos_embed

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")

        for batch in pbar:
            # DataLoader 返回的是 [images, labels]，我们需要解包
            # batch[0] 是图像 Tensor, batch[1] 是标签(全是0，忽略)
            images = batch[0]

            images = images.to(self.device)
            B = images.shape[0]

            # 动态生成 Mask
            context_idx, target_idx, target_pos_embed = self.generate_masks(B)
            with torch.cuda.amp.autocast():
                # 前向传播
                prediction, targets = self.model(images, context_idx, target_idx, target_pos_embed)

                # 计算损失：表征空间的 L2 距离 [cite: 157, 158]
                loss = F.mse_loss(prediction, targets)

            # 反向传播
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # EMA 更新
            self.update_ema_target_encoder()

            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})

        return total_loss / len(self.train_loader)

# 使用示例 (在 main.py 中调用)
