import pandas as pd
import os
import shutil
from pathlib import Path
import time


def efficient_match_images(excel_path, image_folder, output_folder, image_column='image_name'):
    """
    高效版：适合处理大量图片
    """
    start_time = time.time()

    try:
        print("正在读取Excel文件...")
        df = pd.read_excel(excel_path)

        if image_column not in df.columns:
            print(f"错误: 没有找到列 '{image_column}'")
            return

        # 获取图片名称集合（去重）
        image_names = set(str(name).strip() for name in df[image_column].dropna())
        print(f"Excel中有 {len(image_names)} 个唯一的图片名称")

        # 创建输出文件夹
        output_path = Path(output_folder)
        output_path.mkdir(exist_ok=True)

        # 支持的图片格式
        extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp'}

        # 分步处理：先建立索引
        print("正在建立图片文件名索引...")
        # 只索引文件名（不含扩展名）
        file_index = {}

        for root, dirs, files in os.walk(image_folder):
            for file in files:
                file_path = Path(root) / file
                if file_path.suffix.lower() in extensions:
                    # 使用文件名（不含扩展名）作为键
                    stem = file_path.stem
                    # 只存储路径，不加载到内存
                    file_index[stem] = file_path

        print(f"建立了 {len(file_index)} 个图片文件的索引")

        # 匹配并复制
        matched = 0
        not_found = []

        print("开始匹配和复制...")
        for img_name in image_names:
            # 尝试直接匹配
            if img_name in file_index:
                src_path = file_index[img_name]
                dst_path = output_path / src_path.name
                shutil.copy2(src_path, dst_path)
                matched += 1
            else:
                # 尝试去除可能的扩展名
                name_without_ext = img_name.split('.')[0]
                if name_without_ext in file_index:
                    src_path = file_index[name_without_ext]
                    dst_path = output_path / src_path.name
                    shutil.copy2(src_path, dst_path)
                    matched += 1
                else:
                    not_found.append(img_name)

            # 显示进度
            if matched % 1000 == 0:
                print(f"已处理 {matched} 个文件...")

        # 输出结果
        print("\n" + "=" * 50)
        print(f"处理完成！用时: {time.time() - start_time:.2f} 秒")
        print(f"成功匹配: {matched}/{len(image_names)}")
        print(f"匹配率: {matched / len(image_names) * 100:.2f}%")

        if not_found:
            with open("未找到的图片.txt", 'w', encoding='utf-8') as f:
                for name in not_found:
                    f.write(f"{name}\n")
            print(f"未找到的 {len(not_found)} 个图片已保存到文件")

    except Exception as e:
        print(f"错误: {e}")


# 使用示例
if __name__ == "__main__":
    efficient_match_images(
        excel_path="/data/team/huchengwei/fundus/extract_pictures_eryuan_KOWA/paired_fundus_image_dramdrvo.xlsx",
        image_folder="/data/team/huchengwei/fundus/extract_pictures_eryuan_KOWA/train",
        output_folder="/data/team/huchengwei/fundus/fundus_img"
    )