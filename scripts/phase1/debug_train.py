#模型热力图生成
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import cv2
import numpy as np
from pathlib import Path
import sys
from PIL import Image
from torchvision import transforms
# 添加路径以导入你的模型
current_file = Path(__file__).resolve()  # 当前脚本绝对路径：D:\hnyky\i-jepa\BioCliFM\scripts\phase2_sig\eval_siglip.py
# 向上找3级到i-jepa根目录：scripts/phase2_sig/ -> scripts/ -> BioCliFM/ -> i-jepa/
ijepa_root = current_file.parents[2]
sys.path.insert(0, str(ijepa_root))  # 把i-jepa加入Python搜索路径，才能找到clip_finetune
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image
from models.oije_core import OcularIJEPA


# --- 配置 ---
CHECKPOINT_PATH = "checkpoints/best_loss.pth"  # 或者 best_loss.pth
IMAGE_PATH = "D:/hnyky/i-jepa/tmp/merged_images/20250215_114813_397_4.png"  # 替换为你的一张包含病灶的OCT图像
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def visualize_attention(model, img_path):
    # 1. 预处理
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    raw_img = Image.open(img_path).convert('RGB')
    img_tensor = transform(raw_img).unsqueeze(0).to(DEVICE)

    # 2. 获取 Attention Map
    model.eval()
    with torch.no_grad():
        # 获取 Target Encoder 最后一层的 Attention
        attn_weights = model.target_encoder(img_tensor, return_last_attention=True)

        # 3. 智能维度处理 (关键修复)
    # 取出第一个样本
    attn_sample = attn_weights[0]  # [Num_Heads, 196, 196] 或 [196, 196]

    # 检测是“分头”还是“合并头”
    if attn_sample.dim() == 2:
        # 情况A: [196, 196] -> 说明模型还是返回了平均后的权重
        print("[警告] 模型返回的是合并后的注意力，无法查看独立Head。建议修改 oije_core.py。")
        # 伪造一个 Head 维度，方便后续统一处理
        attn_heads = attn_sample.unsqueeze(0)  # [1, 196, 196]
    else:
        # 情况B: [Num_Heads, 196, 196] -> 成功获取独立 Head
        attn_heads = attn_sample

    num_heads = attn_heads.shape[0]
    print(f"成功解析 {num_heads} 个注意力头。")

    # 4. 绘图布局
    cols = 4
    rows = (num_heads + 2 + cols - 1) // cols
    plt.figure(figsize=(4 * cols, 4 * rows))

    # 子图1: 原图
    original_img = np.array(raw_img.resize((224, 224)))
    plt.subplot(rows, cols, 1)
    plt.imshow(original_img)
    plt.title("Original OCT")
    plt.axis('off')

    # 子图2: 综合平均图
    if num_heads > 1:
        avg_attn = attn_heads.mean(dim=0).mean(dim=0)  # [196]
    else:
        avg_attn = attn_heads[0].mean(dim=0)

    heatmap_avg = generate_heatmap(avg_attn)
    overlay_avg = apply_heatmap(original_img, heatmap_avg)
    plt.subplot(rows, cols, 2)
    plt.imshow(cv2.cvtColor(overlay_avg, cv2.COLOR_BGR2RGB))
    plt.title("Average Attention")
    plt.axis('off')

    # 子图3 ~ N: 各个 Head
    for i in range(num_heads):
        # 计算该 Head 的 Sensitivity Map (列均值)
        head_attn = attn_heads[i].mean(dim=0)  # [196, 196] -> [196]

        heatmap_head = generate_heatmap(head_attn)
        overlay_head = apply_heatmap(original_img, heatmap_head)

        plt.subplot(rows, cols, i + 3)
        plt.imshow(cv2.cvtColor(overlay_head, cv2.COLOR_BGR2RGB))
        plt.title(f"Head {i}")
        plt.axis('off')

    plt.tight_layout()
    plt.savefig("attention_multi_head.png", dpi=150)
    print("结果已保存为 attention_multi_head.png")
    plt.show()


def generate_heatmap(attn_tensor):
    # attn_tensor shape 必须是 [196]
    num_patches = attn_tensor.shape[0]
    grid_size = int(np.sqrt(num_patches))

    heatmap = attn_tensor.reshape(grid_size, grid_size).cpu().numpy()

    # 背景抑制
    heatmap[0:2, :] = 0
    heatmap[-2:, :] = 0

    # 归一化
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    heatmap = heatmap ** 2.0  # 对比度增强
    return heatmap


def apply_heatmap(original_img, heatmap_np):
    heatmap_resized = cv2.resize(heatmap_np, (224, 224))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    original_bgr = cv2.cvtColor(original_img, cv2.COLOR_RGB2BGR)
    return cv2.addWeighted(original_bgr, 0.6, heatmap_color, 0.4, 0)

def main():
    # 初始化模型
    print("正在加载模型...")
    model = OcularIJEPA().to(DEVICE)

    # 加载权重
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    # 注意：检查 key 是否匹配。如果你的 checkpoint 里有 'model_state_dict'
    state_dict = checkpoint['model_state_dict']

    # 如果是因为多卡训练导致的 module. 前缀，需要去除
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k.replace("module.", "")
        new_state_dict[name] = v

    model.load_state_dict(new_state_dict)
    print(f"权重加载成功: {CHECKPOINT_PATH}")

    visualize_attention(model, IMAGE_PATH)


if __name__ == "__main__":
    main()