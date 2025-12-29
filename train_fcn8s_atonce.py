import argparse
import os
import os.path as osp
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pytorch_fcn.datasets.camvid import CamVidSegmentation
from pytorch_fcn.models.mobilenet_unet import MobileNetV3UNet


def compute_miou(pred, target, n_class=12):
    pred = torch.argmax(pred, dim=1).cpu().numpy()
    target = target.cpu().numpy()
    intersection = np.zeros(n_class)
    union = np.zeros(n_class)
    for cls in range(n_class):
        pred_cls = (pred == cls)
        target_cls = (target == cls)
        intersection[cls] = np.sum(pred_cls & target_cls)
        union[cls] = np.sum(pred_cls | target_cls)
    return np.mean(intersection / (union + 1e-8))


class FCNTrainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
        self.log_dir = osp.join('logs', f'fcn_final_{time.strftime("%Y%m%d_%H%M%S")}')
        os.makedirs(self.log_dir, exist_ok=True)

        # 核心属性（极简配置）
        self.best_miou = 0.0
        self.train_loader, self.val_loader = self._build_dataloaders()
        self.model = self._build_model().to(self.device)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=args.lr, weight_decay=5e-5)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=1000, gamma=0.8)
        self.criterion = self._build_criterion()

    def _build_dataloaders(self):
        """极简数据加载（确保不报错）"""
        data_dir = r"D:\commoncode\python\FCN_8\pytorch-fcn\data\CamVid_preprocessed"
        train_dataset = CamVidSegmentation(data_dir, split='train')
        val_dataset = CamVidSegmentation(data_dir, split='val', transform={'resize': 320})

        train_loader = DataLoader(
            train_dataset, batch_size=self.args.batch_size, shuffle=True,
            num_workers=2, pin_memory=True, drop_last=True  # 减少workers避免Windows报错
        )
        val_loader = DataLoader(
            val_dataset, batch_size=self.args.batch_size, shuffle=False,
            num_workers=2, pin_memory=True
        )
        print(f"✅ 数据集：训练集{len(train_dataset)} | 验证集{len(val_dataset)}")
        return train_loader, val_loader

    def _build_model(self):
        """无dropout，全编码器可训练"""
        model = MobileNetV3UNet(n_class=12, input_size=320)
        for param in model.encoder_features.parameters():
            param.requires_grad = True
        print("✅ 模型：MobileNetV3-UNet（全可训练+无dropout）")
        return model

    def _build_criterion(self):
        """类别权重适配CamVid"""
        class_weights = torch.tensor([1.0, 1.5, 2.0, 2.0, 2.0, 2.0, 2.5, 2.0, 1.5, 2.0, 2.0, 2.0], dtype=torch.float32)
        return nn.CrossEntropyLoss(weight=class_weights.to(self.device))

    def train_step(self):
        """单轮训练（梯度累积+快速收敛）"""
        self.model.train()
        total_loss = 0.0
        start_time = time.time()

        for batch_idx, (data, target) in enumerate(self.train_loader):
            data, target = data.to(self.device), target.to(self.device)
            output = self.model(data)
            loss = self.criterion(output, target) / self.args.gradient_accumulation

            loss.backward()
            if (batch_idx + 1) % self.args.gradient_accumulation == 0:
                self.optimizer.step()
                self.optimizer.zero_grad()
                self.scheduler.step()

            total_loss += loss.item() * self.args.gradient_accumulation

            # 日志简化（每10批次打印一次）
            if (batch_idx + 1) % 10 == 0:
                avg_loss = total_loss / (batch_idx + 1)
                lr = self.optimizer.param_groups[0]['lr']
                print(f"📦 批次{batch_idx + 1}/{len(self.train_loader)} | 损失：{avg_loss:.4f} | LR：{lr:.6f}")

            # 达到最大迭代数停止
            if (batch_idx + 1) * self.args.gradient_accumulation >= self.args.max_iteration:
                break

        print(f"✅ 训练完成 | 平均损失：{total_loss / len(self.train_loader):.4f} | 耗时：{time.time() - start_time:.2f}s")
        return total_loss / len(self.train_loader)

    def validate_step(self):
        """单轮验证（极简逻辑）"""
        self.model.eval()
        total_miou = 0.0
        with torch.no_grad():
            for data, target in self.val_loader:
                data, target = data.to(self.device), target.to(self.device)
                total_miou += compute_miou(self.model(data), target)
        avg_miou = total_miou / len(self.val_loader)
        print(f"📊 验证mIoU：{avg_miou:.4f} | 最佳mIoU：{self.best_miou:.4f}")
        return avg_miou

    def save_model(self, avg_miou):
        """简化保存：只保存最佳和最终模型"""
        if avg_miou > self.best_miou:
            self.best_miou = avg_miou
            best_path = osp.join(self.log_dir, f'best_miou{avg_miou:.3f}.pth')
            torch.save(self.model.state_dict(), best_path)
            print(f"🏆 保存最佳模型 → {best_path}")

        # 每次验证都保存最新模型（避免白训练）
        latest_path = osp.join(self.log_dir, 'latest_model.pth')
        torch.save(self.model.state_dict(), latest_path)

    def train(self):
        """主训练逻辑（极简无冗余）"""
        print(
            f"\n🚀 开始训练 | 配置：batch={self.args.batch_size} | lr={self.args.lr} | 累积={self.args.gradient_accumulation} | 最大迭代={self.args.max_iteration}")
        epoch = 1
        while True:
            self.train_step()
            avg_miou = self.validate_step()
            self.save_model(avg_miou)

            # 检查是否完成训练
            if epoch * len(self.train_loader) * self.args.gradient_accumulation >= self.args.max_iteration:
                final_path = osp.join(self.log_dir, f'final_best_miou{self.best_miou:.3f}.pth')
                torch.save(self.model.state_dict(), final_path)
                print(f"\n🎉 训练结束！最终最佳模型 → {final_path}")
                print(f"📊 最终最佳mIoU：{self.best_miou:.4f}")
                break
            epoch += 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-g', '--gpu', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--lr', type=float, default=3.75e-4)
    parser.add_argument('--max-iteration', type=int, default=5000)
    parser.add_argument('--gradient-accumulation', type=int, default=2)
    args = parser.parse_args()
    FCNTrainer(args).train()