import os
import random
import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Dataset, Subset
from PIL import Image
import numpy as np


class OcularDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        """
        针对 OCT 图像的自定义数据集读取
        路径: sftp://jiatang-test005@10.100.132.11/data/team/huchengwei/data/merged_images
        """
        self.root_dir = root_dir
        self.image_paths = [os.path.join(root_dir, f) for f in os.listdir(root_dir) if
                            f.endswith(('.jpg', '.png', '.jpeg', '.bmp'))]
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        # 打开图像并转为RGB (ViT通常处理3通道)
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, 0  # 预训练阶段不需要标签


class IJEPAMaskCollator:
    """
    I-JEPA 核心掩码生成器 [cite: 140, 391]
    实现论文中的 Multi-block Masking：
    1. 采样 1 个 Context Block (scale 0.85-1.0)
    2. 采样 M 个 Target Blocks (scale 0.15-0.2)
    3. 确保 Context 不包含 Target 的信息（空间去重叠）
    """

    def __init__(self, input_size=224, patch_size=16,
                 enc_mask_scale=(0.85, 1.0),
                 pred_mask_scale=(0.15, 0.2),
                 n_masks=4):  # 论文推荐 M=4 [cite: 143]
        self.input_size = input_size
        self.patch_size = patch_size
        self.grid_size = input_size // patch_size
        self.enc_mask_scale = enc_mask_scale
        self.pred_mask_scale = pred_mask_scale
        self.n_masks = n_masks

    def __call__(self, batch):
        # 这里简化实现：返回图像和对应的掩码坐标
        # 实际 I-JEPA 实现需要复杂的坐标采样逻辑来生成 mask indices
        # 为了适配 16GB 显存，我们将在 Trainer 中进行动态 Masking
        # Collator 主要负责堆叠图像
        images = [item[0] for item in batch]
        images = torch.stack(images, dim=0)
        return images


def get_dataloaders(data_path, batch_size=16):  # 5060Ti 建议 Batch Size 16-32
    # 基础预处理
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    dataset = OcularDataset(data_path, transform=transform)

    # 划分数据集 60% 20% 20%
    total_size = len(dataset)
    train_size = int(0.6 * total_size)
    val_size = int(0.2 * total_size)
    test_size = total_size - train_size - val_size

    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size, test_size], generator=torch.Generator().manual_seed(42)
    )

    # I-JEPA 需要特殊的 Collator 来处理掩码逻辑，这里简化为在 Trainer 中处理
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader