import pandas as pd
import os
from pathlib import Path


def simple_create_matched_excel(excel_path, merged_folder, image_column='image_name'):
    """
    简化版：从merged文件夹创建匹配的Excel
    """
    # 1. 获取merged文件夹中的所有图片文件名
    merged_path = Path(merged_folder)
    image_files = [f.name for f in merged_path.iterdir()
                   if f.is_file() and f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.gif', '.bmp'}]

    if not image_files:
        print("错误: merged文件夹中没有图片文件")
        return

    # 创建文件名集合（带扩展名）
    filename_set = set(image_files)

    # 2. 读取原始Excel
    df = pd.read_excel(excel_path)

    # 3. 筛选匹配的行
    # 使用布尔索引筛选出ImageName在filename_set中的行
    matched_df = df[df[image_column].isin(filename_set)].copy()

    # 4. 保存结果
    output_path = merged_path / "/data/team/huchengwei/clip_finetune/fundus_merged.xlsx"
    matched_df.to_excel(output_path, index=False)

    # 打印统计信息
    print(f"处理完成！")
    print(f"原始Excel行数: {len(df)}")
    print(f"匹配到的行数: {len(matched_df)}")
    print(f"匹配率: {len(matched_df) / len(df) * 100:.2f}%")
    print(f"文件已保存到: {output_path}")


# 使用示例
if __name__ == "__main__":
    simple_create_matched_excel("/data/team/huchengwei/fundus/extract_pictures_eryuan_KOWA/paired_fundus_image_dramdrvo.xlsx", "/data/team/huchengwei/fundus/extract_pictures_eryuan_KOWA/train")
