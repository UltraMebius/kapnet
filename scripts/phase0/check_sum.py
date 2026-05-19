import os

# 定义两个目标文件夹路径（可直接修改，建议用绝对路径避免路径问题）
FOLDER1 = "merged_p1"
FOLDER2 = "merged_p2"

# 定义需要识别的常见图片格式（小写，覆盖主流格式，可按需添加）
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff", ".webp"}

def get_image_filenames(folder_path):
    """获取指定文件夹下所有图片的文件名（去重、仅保留图片）"""
    image_files = set()  # 用集合自动去重，同一文件夹内重名图片只算1个
    if not os.path.exists(folder_path):
        print(f"提示：文件夹 {folder_path} 不存在，按空文件夹处理")
        return image_files
    # 遍历文件夹内所有文件（仅一级，不遍历子文件夹）
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        # 仅处理文件，跳过文件夹；判断后缀是否为图片格式
        if os.path.isfile(file_path):
            file_ext = os.path.splitext(filename)[1].lower()
            if file_ext in IMAGE_EXTENSIONS:
                image_files.add(filename)  # 存入文件名（含后缀）用于跨文件夹去重
    return image_files

# 获取两个文件夹的图片文件名集合
p1_images = get_image_filenames(FOLDER1)
p2_images = get_image_filenames(FOLDER2)

# 合并两个集合（自动去重，得到所有不重复图片）并统计总数
all_unique_images = p1_images.union(p2_images)
unique_count = len(all_unique_images)

# 输出结果（可选打印明细，如需注释掉即可）
print(f"merged_p1 文件夹图片数量：{len(p1_images)}")
print(f"merged_p2 文件夹图片数量：{len(p2_images)}")
print("-" * 30)
print(f"两个文件夹内不重复的图片总数：{unique_count}")