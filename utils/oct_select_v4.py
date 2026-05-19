import os
import shutil
import warnings
from pathlib import Path
from multiprocessing import Pool, cpu_count

import cv2
import numpy as np
from tqdm import tqdm

warnings.filterwarnings("ignore")


class OCTNoiseClassifier:
    """
    只优先剔除“雪花噪声/黑底白点”类型的噪声图：
    - 检测重点放在黑色背景区域的白色散点、雪花纹路、高频噪声
    - 其它“无关图/裁剪问题/低对比”等暂不强行判噪声，避免误删
    """

    # -------------------------
    # 可调参数（默认更偏“高精度低误删”）
    # -------------------------
    # 说明：你给的噪声样例属于“黑底上密集白点/雪花纹路”，
    # 原先用很小的形态学核 + 取最大连通域，容易把背景打碎导致 background_ratio 很小。
    # 下面这套默认参数更偏向“稳定命中雪花噪声、尽量不误伤正常OCT”。
    BG_THRESH_INV = 35              # 背景提取：<=35 视为背景（黑）
    WHITE_SPOT_THRESH = 80          # 白点阈值提高到 80：只统计“明显白点/雪花”，减少把灰度噪声当白点
    MIN_BG_RATIO = 0.05             # 背景区域占比太小仍会走兜底规则（见 classify_image），不再直接放过
    WHITE_RATIO_NOISE = 0.04        # 背景白点比例超过该值 -> 噪声（以 WHITE_SPOT_THRESH=80 为基准）
    # 重要：OCT 本身存在散斑(speckle)。为了避免把“可用但略有散斑”的图误删，
    # 雪花规则改为“极端雪花才触发”，并且必须同时满足白点比例 + 小斑点数量。
    SNOWFLAKE_SCORE_NOISE = 25.0    # 仅当雪花评分非常高才判噪声
    SNOWFLAKE_MIN_WHITE_RATIO = 0.03
    SNOWFLAKE_MIN_BLOBS = 300
    BG_NOISE_SCORE_NOISE = 6        # 综合噪声评分超过该值 -> 噪声（默认6）
    HF_VAR_NOISE = 120              # 背景高频方差超过该值且白点比例不低 -> 噪声（默认120）
    HF_MIN_WHITE_RATIO = 0.01       # 高频规则需要的最小白点比例（默认1%）
    MANY_SMALL_BLOBS = 120          # 小斑点数量阈值（默认120）
    SMALL_BLOB_AVG_SIZE = 4.5       # 小斑点平均大小阈值（默认4.5）

    def __init__(self, source_dir, normal_dir, deleted_dir, keep_structure=True):
        """
        Args:
            source_dir: 原始图片目录
            normal_dir: 正常图片输出目录
            deleted_dir: 噪声图片输出目录
            keep_structure: 是否保留原目录结构（强烈建议 True，避免同名覆盖）
        """
        self.source_dir = Path(source_dir)
        self.normal_dir = Path(normal_dir)
        self.deleted_dir = Path(deleted_dir)
        self.keep_structure = keep_structure

        # 确保输出目录存在
        self.normal_dir.mkdir(parents=True, exist_ok=True)
        self.deleted_dir.mkdir(parents=True, exist_ok=True)

        # 统计信息
        self.stats = {"total": 0, "normal": 0, "noise": 0, "invalid": 0, "error": 0}

    # -------------------------
    # 扫描与路径处理
    # -------------------------
    def find_all_images(self):
        """
        查找所有图片文件（按路径唯一，不做“同名同尺寸”去重，避免误丢大量不同图片）
        """
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".jfif", ".webp"}
        all_files = []
        for p in self.source_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in exts:
                all_files.append(p)
        return all_files

    def build_target_path(self, target_root: Path, img_path: Path) -> Path:
        """
        构建输出路径：
        - keep_structure=True: 保留 source_dir 下相对路径
        - keep_structure=False: 扁平化输出到根目录（同名会自动加后缀）
        """
        if self.keep_structure:
            rel = img_path.relative_to(self.source_dir)
            target_path = target_root / rel
            target_path.parent.mkdir(parents=True, exist_ok=True)
            return target_path

        # 扁平化：仅文件名
        target_root.mkdir(parents=True, exist_ok=True)
        target_path = target_root / img_path.name
        if not target_path.exists():
            return target_path

        # 同名冲突：追加后缀
        base, ext = img_path.stem, img_path.suffix
        counter = 1
        while True:
            candidate = target_root / f"{base}_{counter}{ext}"
            if not candidate.exists():
                return candidate
            counter += 1

    # -------------------------
    # 背景提取与噪声检测
    # -------------------------
    def extract_background_region(self, gray_image: np.ndarray):
        """
        提取黑色背景区域掩码 + 背景像素
        """
        h, w = gray_image.shape[:2]

        # 1) 基于灰度阈值提取“暗背景候选”（黑底区域在雪花噪声下会被打碎）
        _, binary_background = cv2.threshold(
            gray_image, self.BG_THRESH_INV, 255, cv2.THRESH_BINARY_INV
        )

        # 2) 形态学：用更大的闭运算核把“雪花噪声导致的背景碎片”连起来
        #    核大小按分辨率自适应：min(h,w)*1%（并限制在 5~21 的奇数）
        k = int(max(5, round(min(h, w) * 0.01)))
        k = min(k, 21)
        if k % 2 == 0:
            k += 1
        kernel = np.ones((k, k), np.uint8)
        binary_background = cv2.morphologyEx(binary_background, cv2.MORPH_CLOSE, kernel)
        # 开运算用较小核，避免把非背景区域过度抹平
        kernel_open = np.ones((3, 3), np.uint8)
        binary_background = cv2.morphologyEx(binary_background, cv2.MORPH_OPEN, kernel_open)

        # 3) 连通域：优先取最大连通域；若仍过小（背景被打碎/极端噪声），退化为“所有暗背景”
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_background, connectivity=8)

        background_mask = np.zeros_like(gray_image, dtype=np.uint8)
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            max_area_idx = int(np.argmax(areas)) + 1
            background_mask = (labels == max_area_idx).astype(np.uint8) * 255

        bg_ratio = float(np.mean(background_mask > 0))
        if bg_ratio < 0.03:
            # 最大连通域太小：直接用全部暗背景像素作为背景掩码
            background_mask = (binary_background > 0).astype(np.uint8) * 255

        background_pixels = gray_image[background_mask > 0]
        return background_mask, background_pixels

    def detect_background_noise(self, gray_image: np.ndarray):
        """
        专门检测背景区域的“白点/雪花纹路”噪声特征
        """
        h, w = gray_image.shape[:2]
        results = {}

        background_mask, background_pixels = self.extract_background_region(gray_image)
        bg_area = int(np.sum(background_mask > 0))
        background_ratio = bg_area / max(1, h * w)
        results["background_ratio"] = background_ratio

        if bg_area == 0:
            # 无明显背景
            results.update({
                "background_mean": 0.0,
                "background_std": 0.0,
                "background_white_spots": 0,
                "background_white_ratio": 0.0,
                "background_blob_count": 0,
                "background_avg_blob_size": 0.0,
                "background_max_blob_size": 0,
                "background_snowflake_score": 0.0,
                "background_high_freq": 0.0,
                "background_noise_score": 0
            })
            return results

        bg_mean = float(np.mean(background_pixels))
        bg_std = float(np.std(background_pixels))
        results["background_mean"] = bg_mean
        results["background_std"] = bg_std

        # 背景区域中找“白点”
        background_region = cv2.bitwise_and(gray_image, gray_image, mask=background_mask)
        _, white_spots = cv2.threshold(background_region, self.WHITE_SPOT_THRESH, 255, cv2.THRESH_BINARY)

        white_spots_count = int(np.sum(white_spots > 0))
        white_spots_ratio = white_spots_count / max(1, bg_area)

        results["background_white_spots"] = white_spots_count
        results["background_white_ratio"] = float(white_spots_ratio)

        # 白点连通域分析
        blob_count = 0
        avg_blob_size = 0.0
        max_blob_size = 0
        snowflake_score = 0.0

        if white_spots_count > 0:
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats(white_spots.astype(np.uint8), connectivity=8)
            if num_labels > 1:
                blob_sizes = stats[1:, cv2.CC_STAT_AREA].astype(np.float32)
                blob_count = int(blob_sizes.size)
                avg_blob_size = float(np.mean(blob_sizes)) if blob_count else 0.0
                max_blob_size = int(np.max(blob_sizes)) if blob_count else 0

                # 雪花噪声：大量很小斑点越多越像“雪花”
                small_blobs = int(np.sum(blob_sizes < 10))
                snowflake_score = (small_blobs / max(1, bg_area)) * 1000.0

        results["background_blob_count"] = blob_count
        results["background_avg_blob_size"] = avg_blob_size
        results["background_max_blob_size"] = max_blob_size
        results["background_snowflake_score"] = float(snowflake_score)

        # 背景高频噪声（拉普拉斯方差）
        background_only = cv2.bitwise_and(gray_image, gray_image, mask=background_mask)
        laplacian = cv2.Laplacian(background_only, cv2.CV_64F)
        hf_var = float(np.var(laplacian[background_mask > 0])) if bg_area > 0 else 0.0
        results["background_high_freq"] = hf_var

        # 综合噪声评分（更保守）
        noise_score = 0

        # 白点比例（WHITE_SPOT_THRESH=80 后，正常背景一般很低；噪声会显著升高）
        if white_spots_ratio > 0.12:
            noise_score += 3
        elif white_spots_ratio > 0.08:
            noise_score += 2
        elif white_spots_ratio > 0.05:
            noise_score += 1

        # 雪花纹路（大量小斑点）
        if snowflake_score > 4:
            noise_score += 2
        elif snowflake_score > 2:
            noise_score += 1

        # 高频 + 白点（避免高频但无白点的误判）
        if hf_var > 200 and white_spots_ratio > 0.05:
            noise_score += 2
        elif hf_var > 120 and white_spots_ratio > 0.03:
            noise_score += 1

        # 背景不均匀（std大）提示噪声
        if bg_std > 12 and white_spots_ratio > 0.01:
            noise_score += 1

        results["background_noise_score"] = int(noise_score)
        return results

    # -------------------------
    # 单图分析与分类
    # -------------------------
    def analyze_image(self, img_path: Path):
        try:
            img = cv2.imread(str(img_path))
            if img is None:
                return {"valid": False, "error": "无法读取图片", "file": img_path.name, "path": img_path}

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape[:2]

            # 仅做噪声相关特征（先不强行处理无关图/裁剪问题）
            bg_noise = self.detect_background_noise(gray)

            return {
                "valid": True,
                "file": img_path.name,
                "path": img_path,
                "height": h,
                "width": w,
                **bg_noise,
            }
        except Exception as e:
            return {"valid": False, "error": str(e), "file": img_path.name, "path": img_path}

    def classify_image(self, analysis_result: dict):
        """
        按你的要求：优先剔除“雪花噪声/黑底白点”噪声图。
        其它问题（无关图、裁剪异常）暂不强行判噪声，以减少误删。
        """
        if not analysis_result.get("valid", False):
            return "invalid"

        bg_ratio = analysis_result.get("background_ratio", 0.0)
        # 背景区域太少时，指标会更不稳定：改为“只在强证据下判噪声”，否则保守当 normal
        small_bg = bg_ratio < self.MIN_BG_RATIO

        white_ratio = analysis_result.get("background_white_ratio", 0.0)
        snowflake_score = analysis_result.get("background_snowflake_score", 0.0)
        noise_score = analysis_result.get("background_noise_score", 0)
        hf_var = analysis_result.get("background_high_freq", 0.0)

        # 小背景兜底：阈值更严格，避免误删
        if small_bg:
            if white_ratio >= self.WHITE_RATIO_NOISE * 1.5:
                return "noise"
            if hf_var >= self.HF_VAR_NOISE * 2 and white_ratio >= self.HF_MIN_WHITE_RATIO:
                return "noise"
            # 小背景时雪花指标更不稳定：只有“极端雪花 + 白点比例足够 + 小斑点数量足够”才判噪声
            if (snowflake_score >= self.SNOWFLAKE_SCORE_NOISE * 1.2 and
                    white_ratio >= self.SNOWFLAKE_MIN_WHITE_RATIO and
                    analysis_result.get("background_blob_count", 0) >= self.SNOWFLAKE_MIN_BLOBS):
                return "noise"
            if noise_score >= self.BG_NOISE_SCORE_NOISE + 2:
                return "noise"
            return "normal"

        # 规则1：背景白点比例过高（最直观雪花噪声）
        if white_ratio >= self.WHITE_RATIO_NOISE:
            return "noise"

        # 规则2：极端雪花（必须同时满足：雪花评分高 + 白点比例不低 + 小斑点数量多）
        # 这样可以避免把“可用但带散斑(speckle)”的 OCT 误删。
        if (snowflake_score >= self.SNOWFLAKE_SCORE_NOISE and
                white_ratio >= self.SNOWFLAKE_MIN_WHITE_RATIO and
                analysis_result.get("background_blob_count", 0) >= self.SNOWFLAKE_MIN_BLOBS):
            return "noise"

        # 规则3：综合评分
        if noise_score >= self.BG_NOISE_SCORE_NOISE:
            return "noise"

        # 规则4：高频很强 + 有一定白点
        if hf_var >= self.HF_VAR_NOISE and white_ratio >= self.HF_MIN_WHITE_RATIO:
            return "noise"

        # 规则5（已收紧/等价于规则2）：
        # 之前“blob_count>=120 且 avg_blob_size<=4.5”对一些可用 OCT（但背景略有散斑）会误判。
        # 现在不再单独用该规则判噪声，统一交给“极端雪花”规则2 来决定。

        return "normal"

    def process_single_image(self, img_path: Path):
        """
        处理单张图片：noise/invalid -> deleted，其它 -> normal
        """
        try:
            analysis = self.analyze_image(img_path)
            category = self.classify_image(analysis)

            if category == "normal":
                target_root = self.normal_dir
            else:
                target_root = self.deleted_dir

            target_path = self.build_target_path(target_root, img_path)
            target_path.parent.mkdir(parents=True, exist_ok=True)

            # 避免覆盖：同名同路径（keep_structure=True 时很少发生）
            if target_path.exists():
                base = target_path.stem
                ext = target_path.suffix
                counter = 1
                while True:
                    candidate = target_path.with_name(f"{base}_{counter}{ext}")
                    if not candidate.exists():
                        target_path = candidate
                        break
                    counter += 1

            shutil.move(str(img_path), str(target_path))

            return {
                "file": img_path.name,
                "category": category,
                "success": True,
                "background_white_ratio": analysis.get("background_white_ratio", 0.0) if analysis.get("valid", False) else 0.0,
                "background_noise_score": analysis.get("background_noise_score", 0) if analysis.get("valid", False) else 0,
                "background_snowflake_score": analysis.get("background_snowflake_score", 0.0) if analysis.get("valid", False) else 0.0,
                "background_ratio": analysis.get("background_ratio", 0.0) if analysis.get("valid", False) else 0.0,
            }

        except Exception as e:
            return {"file": img_path.name, "category": "error", "error": str(e), "success": False}

    # -------------------------
    # 批处理
    # -------------------------
    def process_batch(self, batch_size=2000, num_workers=None, chunksize=32):
        """
        分批处理，减少内存峰值；用多进程加速。
        """
        all_images = self.find_all_images()
        self.stats["total"] = len(all_images)

        print(f"找到 {len(all_images)} 张图片")
        print("开始分类处理（优先剔除：黑底白点/雪花噪声）...")
        print("=" * 70)

        if num_workers is None:
            num_workers = max(1, (cpu_count() or 4) - 1)

        total_batches = (len(all_images) + batch_size - 1) // batch_size

        for batch_start in range(0, len(all_images), batch_size):
            batch = all_images[batch_start:batch_start + batch_size]
            batch_num = batch_start // batch_size + 1
            print(f"\n处理批次 {batch_num}/{total_batches}（{len(batch)} 张，workers={num_workers}）")

            with Pool(processes=num_workers) as pool:
                results = list(tqdm(
                    pool.imap_unordered(self.process_single_image, batch, chunksize=chunksize),
                    total=len(batch),
                    desc="处理进度"
                ))

            # 更新统计
            for r in results:
                if r.get("success", False):
                    cat = r.get("category", "error")
                    self.stats[cat] = self.stats.get(cat, 0) + 1
                else:
                    self.stats["error"] = self.stats.get("error", 0) + 1

            processed = self.stats.get("normal", 0) + self.stats.get("noise", 0) + self.stats.get("invalid", 0)
            print(f"已处理: {processed}/{self.stats['total']} | normal={self.stats.get('normal',0)} "
                  f"| noise={self.stats.get('noise',0)} | invalid={self.stats.get('invalid',0)} "
                  f"| error={self.stats.get('error',0)}")

            self.save_intermediate_stats(batch_num)

        return self.stats

    def save_intermediate_stats(self, batch_num: int):
        stats_file = self.deleted_dir / f"processing_stats_batch_{batch_num}.txt"
        with open(stats_file, "w", encoding="utf-8") as f:
            f.write(f"批次 {batch_num} 处理统计\n")
            f.write("=" * 70 + "\n")
            f.write(f"总图片数: {self.stats.get('total', 0)}\n")
            f.write(f"正常(normal): {self.stats.get('normal', 0)}\n")
            f.write(f"噪声(noise): {self.stats.get('noise', 0)}\n")
            f.write(f"无效(invalid): {self.stats.get('invalid', 0)}\n")
            f.write(f"错误(error): {self.stats.get('error', 0)}\n")
            f.write(f"时间: {np.datetime64('now')}\n")

    def visualize_noise_detection(self, sample_images=12, seed=42):
        """
        可视化：随机抽样，展示分类与关键指标（不改变任何文件）
        """
        import matplotlib.pyplot as plt

        all_images = self.find_all_images()
        if not all_images:
            print("没有找到图片")
            return

        np.random.seed(seed)
        idxs = np.random.choice(len(all_images), min(sample_images, len(all_images)), replace=False)

        fig, axes = plt.subplots(3, 4, figsize=(16, 12))
        axes = axes.ravel()

        for i, idx in enumerate(list(idxs)[:12]):
            img_path = all_images[idx]
            try:
                img = cv2.imread(str(img_path))
                if img is None:
                    axes[i].set_title(f"{img_path.name}\n(read fail)")
                    axes[i].axis("off")
                    continue

                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                analysis = self.analyze_image(img_path)
                category = self.classify_image(analysis)

                axes[i].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                axes[i].set_title(
                    f"{img_path.name}\ncat={category}\n"
                    f"bg_ratio={analysis.get('background_ratio',0):.2f}, white={analysis.get('background_white_ratio',0):.3f}\n"
                    f"snow={analysis.get('background_snowflake_score',0):.2f}, score={analysis.get('background_noise_score',0)}"
                )
                axes[i].axis("off")
            except Exception as e:
                axes[i].text(0.5, 0.5, f"Error:\n{e}", ha="center", va="center")
                axes[i].axis("off")

        plt.tight_layout()
        out_png = self.deleted_dir / "noise_detection_visualization.png"
        plt.savefig(out_png, dpi=150)
        plt.show()
        print(f"可视化已保存到: {out_png}")


if __name__ == "__main__":
    # 你的固定路径
    SOURCE_DIR = r"D:\script_deleted\eryuan_oct_part2"
    NORMAL_DIR = r"D:\script_deleted\normal"
    DELETED_DIR = r"D:\script_deleted\deleted"

    classifier = OCTNoiseClassifier(SOURCE_DIR, NORMAL_DIR, DELETED_DIR, keep_structure=True)

    print("OCT图片噪声分类器（优先剔除：黑底白点/雪花噪声）")
    print("=" * 70)
    print(f"源目录: {SOURCE_DIR}")
    print(f"正常图片目录: {NORMAL_DIR}")
    print(f"噪声/无效图片目录: {DELETED_DIR}")
    print("（keep_structure=True：会保留原目录层级，避免同名覆盖）")
    print("=" * 70)

    do_visualize = input("是否先可视化噪声检测过程（随机抽样12张，不移动文件）？(y/n): ").lower()
    if do_visualize == "y":
        classifier.visualize_noise_detection(sample_images=12)

    print("\n当前更偏保守的阈值（减少误删）：")
    print(f"1) background_white_ratio >= {classifier.WHITE_RATIO_NOISE} -> noise")
    print(
        f"2) 极端雪花: snowflake_score >= {classifier.SNOWFLAKE_SCORE_NOISE} "
        f"且 white_ratio>={classifier.SNOWFLAKE_MIN_WHITE_RATIO} "
        f"且 blobs>={classifier.SNOWFLAKE_MIN_BLOBS} -> noise"
    )
    print(f"3) background_noise_score >= {classifier.BG_NOISE_SCORE_NOISE} -> noise")
    print(f"4) background_high_freq >= {classifier.HF_VAR_NOISE} 且 white_ratio>={classifier.HF_MIN_WHITE_RATIO} -> noise")
    print("5) (已取消) 仅凭 blob 数量/平均大小不再直接判噪声（避免误删可用OCT）")
    print(f"并且：background_ratio < {classifier.MIN_BG_RATIO} 时会启用更严格的兜底规则（只在强证据下判噪声）\n")

    confirm = input(f"确认开始处理 {SOURCE_DIR} 中的图片并移动到输出目录？(y/n): ").lower()
    if confirm != "y":
        print("操作已取消")
        raise SystemExit(0)

    try:
        stats = classifier.process_batch(batch_size=2000, num_workers=None, chunksize=32)

        print("\n" + "=" * 70)
        print("分类完成！最终统计：")
        print("=" * 70)
        total = stats.get("total", 0)
        print(f"总图片数: {total}")
        if total > 0:
            for k in ["normal", "noise", "invalid", "error"]:
                v = stats.get(k, 0)
                pct = v / max(total, 1) * 100
                print(f"{k}: {v} ({pct:.1f}%)")

        # 生成报告
        log_file = Path(DELETED_DIR) / "classification_final_report.txt"
        with open(log_file, "w", encoding="utf-8") as f:
            f.write("OCT图片分类最终报告（优先剔除：黑底白点/雪花噪声）\n")
            f.write("=" * 70 + "\n")
            f.write(f"处理时间: {np.datetime64('now')}\n")
            f.write(f"源目录: {SOURCE_DIR}\n")
            f.write(f"正常图片目录: {NORMAL_DIR}\n")
            f.write(f"噪声/无效图片目录: {DELETED_DIR}\n")
            f.write(f"keep_structure: {classifier.keep_structure}\n")
            f.write("=" * 70 + "\n")
            f.write(f"总图片数: {total}\n")
            for k in ["normal", "noise", "invalid", "error"]:
                v = stats.get(k, 0)
                pct = v / max(total, 1) * 100
                f.write(f"{k}: {v} ({pct:.1f}%)\n")

            f.write("\n阈值配置：\n")
            f.write(f"BG_THRESH_INV={classifier.BG_THRESH_INV}\n")
            f.write(f"WHITE_SPOT_THRESH={classifier.WHITE_SPOT_THRESH}\n")
            f.write(f"MIN_BG_RATIO={classifier.MIN_BG_RATIO}\n")
            f.write(f"WHITE_RATIO_NOISE={classifier.WHITE_RATIO_NOISE}\n")
            f.write(f"SNOWFLAKE_SCORE_NOISE={classifier.SNOWFLAKE_SCORE_NOISE}\n")
            f.write(f"SNOWFLAKE_MIN_WHITE_RATIO={classifier.SNOWFLAKE_MIN_WHITE_RATIO}\n")
            f.write(f"SNOWFLAKE_MIN_BLOBS={classifier.SNOWFLAKE_MIN_BLOBS}\n")
            f.write(f"BG_NOISE_SCORE_NOISE={classifier.BG_NOISE_SCORE_NOISE}\n")
            f.write(f"HF_VAR_NOISE={classifier.HF_VAR_NOISE}\n")
            f.write(f"HF_MIN_WHITE_RATIO={classifier.HF_MIN_WHITE_RATIO}\n")
            # MANY_SMALL_BLOBS/SMALL_BLOB_AVG_SIZE 当前不再作为直接判噪声依据（规则5已取消）

        print(f"\n详细报告已保存到: {log_file}")

    except KeyboardInterrupt:
        print("\n用户中断处理")
    except Exception as e:
        print(f"\n处理过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
