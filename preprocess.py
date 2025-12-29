import os
import cv2
import numpy as np

# 配置路径（使用原始数据集目录，无需提前修改）
DATA_DIR = r"D:\commoncode\python\FCN_8\pytorch-fcn\data\CamVid"
OUTPUT_DIR = r"D:\commoncode\python\FCN_8\pytorch-fcn\data\CamVid_preprocessed"

# 创建输出目录
for split in ['train', 'val']:
    os.makedirs(os.path.join(OUTPUT_DIR, split), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, f'{split}annot'), exist_ok=True)


# ---------------------- 核心修改：自动匹配标签文件 ----------------------
def get_label_path(img_path, label_dir):
    """根据图像路径，自动匹配正确的标签文件（兼容不同命名规则）"""
    img_name = os.path.basename(img_path)  # 例如：0001TP_006690.png
    img_prefix = os.path.splitext(img_name)[0]  # 去除后缀：0001TP_006690

    # 尝试常见的标签文件命名规则（按你的数据集实际情况调整顺序）
    possible_label_names = [
        f"{img_prefix}_L.png",  # 规则1：_L.png 后缀
        f"{img_prefix}_label.png",  # 规则2：_label.png 后缀
        img_name,  # 规则3：与图像同名（无额外后缀）
        f"{img_prefix}.png"  # 规则4：前缀+png（兜底）
    ]

    # 遍历所有可能的命名，返回存在的标签路径
    for label_name in possible_label_names:
        label_path = os.path.join(label_dir, label_name)
        if os.path.exists(label_path):
            return label_path

    # 若所有规则都不匹配，报错并提示
    raise FileNotFoundError(f"未找到 {img_prefix} 对应的标签文件，请检查标签命名规则！")


# ---------------------- 原有预处理函数不变 ----------------------
def preprocess_img(img_path, output_path):
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"无法读取图像文件：{img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (320, 320), cv2.INTER_LINEAR)
    cv2.imwrite(output_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def preprocess_label(label_path, output_path):
    label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
    if label is None:
        raise FileNotFoundError(f"无法读取标签文件：{label_path}")
    label = cv2.resize(label, (320, 320), cv2.INTER_NEAREST)
    cv2.imwrite(output_path, label)


# ---------------------- 处理训练集和验证集 ----------------------
for split in ['train', 'val']:
    img_dir = os.path.join(DATA_DIR, split)
    label_dir = os.path.join(DATA_DIR, f'{split}annot')  # 标签目录
    output_img_dir = os.path.join(OUTPUT_DIR, split)
    output_label_dir = os.path.join(OUTPUT_DIR, f'{split}annot')

    # 遍历所有图像文件
    for img_name in os.listdir(img_dir):
        if img_name.endswith(('.png', '.jpg')):  # 只处理图像文件
            # 1. 处理图像
            img_path = os.path.join(img_dir, img_name)
            output_img_path = os.path.join(output_img_dir, img_name)
            preprocess_img(img_path, output_img_path)
            print(f"✅ 处理图像：{img_name}")

            # 2. 处理标签（核心：使用自动匹配的标签路径）
            try:
                label_path = get_label_path(img_path, label_dir)  # 自动匹配标签
                label_name = os.path.basename(label_path)  # 获取真实标签文件名
                output_label_path = os.path.join(output_label_dir, label_name)
                preprocess_label(label_path, output_label_path)
                print(f"✅ 处理标签：{label_name}")
            except FileNotFoundError as e:
                print(f"❌ 跳过图像 {img_name}：{e}")

print("\n🎉 数据集预处理完成！")