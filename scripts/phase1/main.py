import os
import sys
import yaml
import torch
import random
import numpy as np
from types import SimpleNamespace
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
#添加路径
current_dir = Path(__file__).parent
project_root = current_dir.parent
sys.path.insert(0, str(project_root))
# 导入自定义模块
from models.oije_core import OcularIJEPA
from trainers.oije_trainer import OcularTrainer
from dataloader.oi_loader import get_dataloaders


def load_config(config_path="/data/team/huchengwei/BioCliFM/configs/train_config.yaml"):
    """
    加载 YAML 配置文件并转换为对象属性访问方式
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件 {config_path} 未找到，请确保文件在项目根目录。")

    with open(config_path, "r", encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)

    # 递归转换字典为 SimpleNamespace，方便用 . 访问
    def dict_to_sns(d):
        for k, v in d.items():
            if isinstance(v, dict):
                d[k] = dict_to_sns(v)
        return SimpleNamespace(**d)

    return dict_to_sns(config_dict)


def set_seed(seed):
    """
    固定随机种子，确保实验可复现
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 针对 CUDNN 的确定性设置 (会稍微降低速度但保证结果一致)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[Info] Random Seed set to: {seed}")


def main():
    # 1. 加载配置
    config = load_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Info] Running on device: cuda m")

    # 2. 设置环境
    set_seed(config.system.seed)

    # 创建日志和模型保存目录
    log_dir = os.path.join("runs", "ocular_experiment")
    ckpt_dir = os.path.join("checkpoints")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    # 初始化 TensorBoard Writer
    writer = SummaryWriter(log_dir=log_dir)
    print(f"[Info] TensorBoard logging to: {log_dir}")

    # 3. 准备数据
    print(f"[Info] Loading data from {config.data.root_dir}...")
    train_loader, val_loader, test_loader = get_dataloaders(
        data_path=config.data.root_dir,
        batch_size=config.data.batch_size
    )
    print(f"[Info] Data loaded. Training batches: {len(train_loader)}")

    # 4. 初始化模型
    # 这里我们根据 config 实例化模型，虽然 OcularIJEPA 类目前的参数是默认的
    # 但建议修改 models/oije_core.py 让其接受 config 参数，或者保持默认
    print("[Info] Initializing OcularIJEPA model...")
    model = OcularIJEPA().to(device)

    # 5. 初始化训练器
    trainer = OcularTrainer(model, train_loader, device=device)

    # 6. 开始训练循环
    print(f"[Info] Start training for {config.optimization.epochs} epochs.")

    best_loss = float('inf')

    for epoch in range(1, config.optimization.epochs + 1):
        # --- 训练一个 Epoch ---
        # train_epoch 方法内部已经包含了 EMA 更新逻辑
        train_loss = trainer.train_epoch(epoch)

        # --- 记录日志 ---
        writer.add_scalar("Loss/Train", train_loss, epoch)
        writer.add_scalar("LR", trainer.optimizer.param_groups[0]['lr'], epoch)

        print(f"Epoch [{epoch}/{config.optimization.epochs}] Average Loss: {train_loss:.6f}")

        # --- 保存检查点 (Checkpoints) ---
        # 策略1: 保存最新的模型 (以便断点续训)
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': trainer.optimizer.state_dict(),
            'loss': train_loss,
        }
        torch.save(checkpoint, os.path.join(ckpt_dir, "latest.pth"))

        # 策略2: 每 20 个 Epoch 保存一次快照
        if epoch % 20 == 0:
            torch.save(checkpoint, os.path.join(ckpt_dir, f"epoch_{epoch}.pth"))
            print(f"[Info] Checkpoint saved: epoch_{epoch}.pth")

        # 策略3: 保存 Loss 最低的模型 (虽然 Pre-training Loss 不完全代表下游性能，但有参考价值)
        if train_loss < best_loss:
            best_loss = train_loss
            torch.save(checkpoint, os.path.join(ckpt_dir, "best_loss.pth"))
            print(f"[Info] New best loss model saved with loss: {best_loss:.6f}")

    print("[Info] Training and Pre-training finished successfully!")
    writer.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[Info] Training interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n[Error] An error occurred: {e}")
        raise e