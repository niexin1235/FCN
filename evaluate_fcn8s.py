
import os
import os.path as osp
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast
import cv2
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

# 导入自定义包（和训练脚本路径一致）
import sys

sys.path.insert(0, '.')
from pytorch_fcn.datasets.camvid import CamVidSegmentation
from pytorch_fcn.models.fcn8s import FCN8sAtOnce

# -------------------------- 配置参数 --------------------------
MODEL_PATH = r"D:\commoncode\python\FCN_8\pytorch-fcn\logs\fcn8s_camvid_20251127_215140\best_model.pth"  # 训练好的最佳模型路径
DATA_DIR = r"D:\commoncode\python\FCN_8\pytorch-fcn\data\CamVid"  # 数据集根目录
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"  # 评估设备（优先GPU）
BATCH_SIZE = 16  # 评估批次（显存允许范围内越大越快）
NUM_CLASSES = 12  # CamVid数据集类别数
# CamVid类别名称（对应标签0~11，用于可视化）
CLASS_NAMES = [
    'Sky', 'Building', 'Pole', 'Road', 'Sidewalk', 'Tree',
    'SignSymbol', 'Fence', 'Car', 'Pedestrian', 'Bicyclist', 'Unlabeled'
]
# 可视化颜色映射（每个类别对应一种颜色，用于标签和预测图上色）
COLOR_MAP = np.array([
    [128, 128, 128], [128, 0, 0], [192, 192, 128], [128, 64, 128],
    [0, 0, 192], [128, 128, 0], [192, 128, 128], [64, 64, 128],
    [64, 0, 128], [64, 64, 0], [0, 128, 192], [0, 0, 0]
], dtype=np.uint8)


# --------------------------------------------------------------

def load_model(model_path, device):
    """加载训练好的FCN8s模型"""
    model = FCN8sAtOnce(n_class=NUM_CLASSES)
    # 加载模型权重（兼容多GPU训练的权重）
    checkpoint = torch.load(model_path, map_location=device,weights_only=False)
    if 'model_state_dict' in checkpoint:
        # 若保存的是完整checkpoint（含iteration、optimizer等）
        state_dict = checkpoint['model_state_dict']
    else:
        # 若保存的是纯模型权重
        state_dict = checkpoint

    # 适配多GPU训练的权重（去除module.前缀）
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    model.load_state_dict(new_state_dict)

    model = model.to(device)
    model.eval()  # 切换到评估模式（关闭dropout、batchnorm冻结）
    print(f"✅ 模型加载成功：{model_path} | 设备：{device}")
    return model


def build_test_dataloader(data_dir, batch_size):
    """构建测试集数据加载器"""
    test_dataset = CamVidSegmentation(
        data_dir=data_dir,
        split='test',  # 用test集评估（若没有则改为'val'）
        transform={'resize': 320}  # 和训练时的输入尺寸一致
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0 if os.name == 'nt' else 4,
        pin_memory=True if torch.cuda.is_available() else False
    )
    print(f"✅ 测试集加载完成：{len(test_dataset)}个样本 | 批次大小：{batch_size}")
    return test_loader


def quantitive_evaluation(model, test_loader, device):
    """量化评估：计算mIoU、像素准确率、各类别IoU"""
    print("\n📊 开始量化评估...")
    hist = np.zeros((NUM_CLASSES, NUM_CLASSES))  # 混淆矩阵（统计各类别预测情况）
    total_pixels = 0
    correct_pixels = 0

    with torch.no_grad():  # 关闭梯度计算，加速+省显存
        for batch_idx, (data, target) in enumerate(test_loader):
            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)

            # 混合精度推理（加速）
            with autocast():
                output = model(data)
            pred = output.argmax(dim=1)  # 预测类别（取概率最大的类别）

            # 统计像素准确率
            mask = (target >= 0) & (target < NUM_CLASSES)  # 过滤无效标签
            correct_pixels += pred[mask].eq(target[mask]).sum().item()
            total_pixels += mask.sum().item()

            # 更新混淆矩阵（用于计算IoU）
            t = target[mask].cpu().numpy().flatten()
            p = pred[mask].cpu().numpy().flatten()
            for ti, pi in zip(t, p):
                hist[ti, pi] += 1

            # 打印进度
            if (batch_idx + 1) % 5 == 0:
                print(f"  进度：{batch_idx + 1}/{len(test_loader)} 批次")

    # 计算指标
    pixel_acc = (correct_pixels / total_pixels) * 100  # 像素准确率
    iou_per_class = np.diag(hist) / (hist.sum(axis=1) + hist.sum(axis=0) - np.diag(hist) + 1e-8)  # 各类别IoU
    mIoU = np.mean(iou_per_class) * 100  # 平均交并比（核心指标）

    # 打印详细结果
    print("\n" + "=" * 60)
    print(f"最终量化评估结果：")
    print(f"像素准确率：{pixel_acc:.2f}%")
    print(f"mIoU（平均交并比）：{mIoU:.2f}%")
    print("\n各类别IoU：")
    for i, (class_name, iou) in enumerate(zip(CLASS_NAMES, iou_per_class)):
        print(f"  {class_name:12s}：{iou * 100:.2f}%")
    print("=" * 60)

    return {
        'pixel_acc': pixel_acc,
        'mIoU': mIoU,
        'iou_per_class': iou_per_class
    }


def visualize_results(model, test_loader, device, save_dir="visualization"):
    """可视化验证：对比原图、模型预测、真实标签（保存+显示）"""
    print("\n🖼️  开始可视化验证...")
    os.makedirs(save_dir, exist_ok=True)
    model.eval()

    with torch.no_grad():
        # 取前5个批次的样本可视化（可调整数量）
        for batch_idx, (data, target) in enumerate(test_loader):
            if batch_idx >= 5:
                break

            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
            with autocast():
                output = model(data)
            pred = output.argmax(dim=1)

            # 遍历批次内的每个样本
            for idx in range(data.shape[0]):
                # 还原原图（tensor→numpy，RGB格式）
                img = data[idx].cpu().numpy().transpose(1, 2, 0)  # (C,H,W)→(H,W,C)
                img = (img * 255).astype(np.uint8)  # 反归一化（训练时除以255）

                # 真实标签上色（灰度图→彩色图）
                gt_label = target[idx].cpu().numpy().astype(np.int64)
                gt_color = COLOR_MAP[gt_label]  # 按类别映射颜色

                # 预测结果上色
                pred_label = pred[idx].cpu().numpy().astype(np.int64)
                pred_color = COLOR_MAP[pred_label]

                # 设置matplotlib正常显示中文和负号
                plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为黑体
                plt.rcParams['axes.unicode_minus'] = False  # 解决保存图像时负号'-'显示为方块的问题

                # 绘制对比图
                fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                axes[0].imshow(img)
                axes[0].set_title("原图")
                axes[0].axis('off')

                axes[1].imshow(pred_color)
                axes[1].set_title("模型预测")
                axes[1].axis('off')

                axes[2].imshow(gt_color)
                axes[2].set_title("真实标签")
                axes[2].axis('off')

                # 保存图片
                save_path = osp.join(save_dir, f"batch_{batch_idx}_sample_{idx}.png")
                plt.tight_layout()
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close()
                print(f"  保存可视化结果：{save_path}")

    print(f"\n✅ 可视化完成！所有结果保存在：{osp.abspath(save_dir)}")


def main():
    # 1. 加载模型
    model = load_model(MODEL_PATH, DEVICE)

    # 2. 构建测试集加载器
    test_loader = build_test_dataloader(DATA_DIR, BATCH_SIZE)

    # 3. 量化评估（核心）
    eval_results = quantitive_evaluation(model, test_loader, DEVICE)

    # 4. 可视化验证（直观查看效果）
    visualize_results(model, test_loader, DEVICE)


if __name__ == '__main__':
    main()