import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
import cv2
import numpy as np
from transformers import BertTokenizer
import sys
import os
from pathlib import Path
# --- Matplotlib 中文支持设置 ---
# 尝试设置字体以支持中文显示 (Linux服务器通常缺少中文字体，如果显示方框，请参考文末注释)
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 添加路径以导入你的模型
current_file = Path(__file__).resolve()  # 当前脚本绝对路径：D:\hnyky\i-jepa\BioCliFM\scripts\phase2_sig\eval_siglip.py
# 向上找3级到i-jepa根目录：scripts/phase2_sig/ -> scripts/ -> BioCliFM/ -> i-jepa/
ijepa_root = current_file.parents[3]
sys.path.insert(0, str(ijepa_root))  # 把i-jepa加入Python搜索路径，才能找到clip_finetune
# 引入你的模型
from clip_finetune.model import OcularSigLIP

# --- 配置 ---
TEST_IMAGE = "D:/hnyky/i-jepa/data/展示（8w）/AMD/老年性黄斑变性/20220726_105241_356_3.png"  # 你的 OCT 图片路径
MODEL_PATH = "D:/hnyky/i-jepa/BioCliFM/checkpoints/phase2/siglip_best.pth"  # 你的权重路径

# 你的候选列表
CANDIDATE_TEXTS_Eng = [
    "神经上皮层局部缺损",
    "RPE层小团状高反射",
    "脉络膜光带反射增强",
    "视网膜内低反射囊腔",
    "黄斑区隆起，视网膜组织全层缺失",
    "视网膜下液体暗区",
    "神经上皮层下可见高反射点",
    "RPE层隆起",
    "正常的视网膜结构，层次清晰"
]
CANDIDATE_TEXTS_CHN = [

]
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def load_model():
    print(f"[Info] Loading model from {MODEL_PATH}...")
    model = OcularSigLIP(embed_dim=512)
    checkpoint = torch.load(MODEL_PATH, map_location='cpu')
    new_state_dict = {k.replace("module.", ""): v for k, v in checkpoint.items()}
    model.load_state_dict(new_state_dict, strict=False)
    model.to(DEVICE)
    model.eval()
    return model


def main():
    model = load_model()
    tokenizer = BertTokenizer.from_pretrained("hfl/chinese-roberta-wwm-ext-large")

    # 1. 图像预处理
    raw_image = Image.open(TEST_IMAGE).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    image_tensor = transform(raw_image).unsqueeze(0).to(DEVICE)

    # 2. 文本预处理
    print(f"[Info] Testing {len(CANDIDATE_TEXTS_Eng)} candidates...")
    text_inputs = tokenizer(
        CANDIDATE_TEXTS_Eng, padding=True, truncation=True, max_length=128, return_tensors='pt'
    ).to(DEVICE)

    # 3. 推理 (获取 Logits 和 Heatmap)
    with torch.no_grad():
        # 特征提取
        img_emb = model.encode_image(image_tensor)
        text_emb = model.encode_text(text_inputs['input_ids'], text_inputs['attention_mask'])

        # 计算得分 (Logits & Probs)
        t = model.criterion.t_prime.exp()
        b = model.criterion.b
        logits = (img_emb @ text_emb.t()) * t + b
        probs = torch.sigmoid(logits).cpu().numpy()[0]
        logits_np = logits.cpu().numpy()[0]

        # 获取 I-JEPA 热力图特征
        features = model.vision_model.context_encoder(image_tensor)
        heatmap = features.norm(dim=-1).view(14, 14).cpu().numpy()
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())

    # 4. 可视化 (改为 1行3列 布局)
    plt.figure(figsize=(20, 6))  # 画布变宽

    # --- 左图：原图 ---
    plt.subplot(1, 3, 1)
    plt.imshow(raw_image)
    plt.title("Original OCT")
    plt.axis('off')

    # --- 中图：热力图 ---
    plt.subplot(1, 3, 2)
    heatmap_resized = cv2.resize(heatmap, raw_image.size)
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(np.array(raw_image), 0.6, heatmap_color, 0.4, 0)
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))

    # 获取第一名用于标题
    top_idx = np.argmax(logits_np)
    plt.title(f"Attention Map\nTop: {CANDIDATE_TEXTS_Eng[top_idx][:10]}...")  # 标题只显示前10个字
    plt.axis('off')

    # --- 右图：文本结果列表 ---
    plt.subplot(1, 3, 3)
    plt.axis('off')  # 关掉坐标轴，只显示字

    # 构建文本内容
    result_str = "【====== Diagnostic results (sorted by raw score) ======)】"

    result_str += "-" * 35 + "\n"

    sorted_indices = np.argsort(logits_np)[::-1]  # 降序

    for i in sorted_indices:
        score = probs[i]
        raw_score = logits_np[i]
        text = CANDIDATE_TEXTS_Eng[i]

        # 格式化每一行
        # 如果是第一名，前面加个标记
        prefix = "★ " if i == sorted_indices[0] else "   "

        result_str += f"{prefix}Logit: {raw_score:.2f} | Prob: {score:.4f}\n"
        # 文本换行处理，防止太长
        if len(text) > 18:
            result_str += f"   {text[:18]}\n   {text[18:]}\n"
        else:
            result_str += f"   {text}\n"
        result_str += "-" * 35 + "\n"

    # 在画布上绘制文本 (x=0.05, y=0.95 表示左上角)
    plt.text(
        0.05, 0.98, result_str,
        fontsize=11,
        # fontfamily='monospace',  # 改成支持中文
        verticalalignment='top',
        transform=plt.gca().transAxes
    )

    # 保存
    save_path = "oct7_chinese.png"
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    print(f"\n[Info] Result saved to {save_path}")


if __name__ == "__main__":
    main()