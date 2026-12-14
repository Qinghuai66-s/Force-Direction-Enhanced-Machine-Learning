"""
完整的晶体EquiformerV2训练脚本
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import wandb
import os
import sys
import json
import yaml
import argparse
from datetime import datetime
from typing import Dict, Optional

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from crystal_equiformer import CrystalEquiformerV2
from crystal_dataset import create_dataloaders


def set_seed(seed: int):
    """设置随机种子"""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class CrystalTrainer:
    """晶体模型训练器"""

    def __init__(
        self,
        model: CrystalEquiformerV2,
        config: Dict,
        device: str = 'cuda'
    ):
        self.model = model.to(device)
        self.config = config
        self.device = device

        # 损失权重
        self.energy_weight = config['training']['energy_weight']
        self.force_weight = config['training']['force_weight']
        self.symmetry_weight = config['training'].get('symmetry_weight', 0.1)

        # 优化器
        self.optimizer = AdamW(
            model.parameters(),
            lr=config['training']['lr'],
            weight_decay=config['training']['weight_decay']
        )

        # 学习率调度器
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config['training']['epochs'],
            eta_min=1e-6
        )

        self.grad_clip = config['training']['grad_clip']
        self.current_epoch = 0

        # 最佳模型追踪
        self.best_val_loss = float('inf')
        self.best_epoch = 0

    def train_epoch(
        self,
        dataloader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """训练一个epoch"""

        self.model.train()
        total_loss = 0.0
        energy_errors = []
        force_errors = []

        pbar = tqdm(dataloader, desc=f'Epoch {epoch:3d}')
        for batch_idx, batch in enumerate(pbar):
            # 移动数据到设备
            batch = self._to_device(batch)

            # 前向传播
            predictions = self.model(
                atomic_numbers=batch['atomic_numbers'],
                positions=batch['positions'],
                edge_index=batch['edge_index'],
                batch=batch['batch'],
                lattice_params=batch['lattice_params'],
                compute_forces=True
            )

            # 计算损失
            loss, loss_dict = self._compute_loss(predictions, batch)

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()

            # 梯度裁剪
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.grad_clip
                )

            self.optimizer.step()

            # 记录
            total_loss += loss.item()
            energy_errors.append(loss_dict['energy'])
            if 'force' in loss_dict:
                force_errors.append(loss_dict['force'])

            # 更新进度条
            postfix = {
                'loss': f"{loss.item():.4f}",
                'E_MAE': f"{np.mean(energy_errors[-10:]):.4f}",
            }
            if force_errors:
                postfix['F_MAE'] = f"{np.mean(force_errors[-10:]):.4f}"
            pbar.set_postfix(postfix)

            # 日志
            if batch_idx % self.config['training']['log_interval'] == 0:
                wandb.log({
                    'train/batch_loss': loss.item(),
                    'train/batch_energy_mae': energy_errors[-1],
                    'train/batch_force_mae': force_errors[-1] if force_errors else 0,
                    'epoch': epoch,
                    'step': epoch * len(dataloader) + batch_idx
                })

        # 更新学习率
        self.scheduler.step()

        # 计算epoch平均指标
        metrics = {
            'loss': total_loss / len(dataloader),
            'energy_mae': np.mean(energy_errors),
            'force_mae': np.mean(force_errors) if force_errors else 0,
            'lr': self.scheduler.get_last_lr()[0]
        }

        return metrics

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """评估模型"""

        self.model.eval()
        total_loss = 0.0
        energy_errors = []
        force_errors = []
        all_predictions = []
        all_targets = []

        for batch in tqdm(dataloader, desc='Evaluating'):
            batch = self._to_device(batch)

            predictions = self.model(
                atomic_numbers=batch['atomic_numbers'],
                positions=batch['positions'],
                edge_index=batch['edge_index'],
                batch=batch['batch'],
                lattice_params=batch['lattice_params'],
                compute_forces=True
            )

            loss, loss_dict = self._compute_loss(predictions, batch)

            total_loss += loss.item()
            energy_errors.append(loss_dict['energy'])
            if 'force' in loss_dict:
                force_errors.append(loss_dict['force'])

            # 保存预测结果（用于后续分析）
            all_predictions.append({
                'energy': predictions['energy'].cpu().numpy(),
                'forces': predictions['forces'].cpu().numpy() if predictions['forces'] is not None else None
            })
            all_targets.append({
                'energy': batch['energy'].cpu().numpy(),
                'forces': batch['forces'].cpu().numpy() if batch['forces'] is not None else None
            })

        metrics = {
            'loss': total_loss / len(dataloader),
            'energy_mae': np.mean(energy_errors),
            'force_mae': np.mean(force_errors) if force_errors else 0
        }

        return metrics

    def _compute_loss(
        self,
        predictions: Dict,
        targets: Dict
    ) -> tuple:
        """计算损失"""

        losses = {}

        # 能量损失
        if 'energy' in targets:
            energy_loss = F.mse_loss(
                predictions['energy'].squeeze(),
                targets['energy'].squeeze()
            )
            losses['energy'] = energy_loss.item()
            loss = self.energy_weight * energy_loss
        else:
            loss = torch.tensor(0.0, device=self.device)

        # 力损失
        if 'forces' in targets and predictions['forces'] is not None:
            force_loss = F.mse_loss(predictions['forces'], targets['forces'])
            losses['force'] = force_loss.item()
            loss = loss + self.force_weight * force_loss

        # 对称性损失
        if 'symmetry_loss' in predictions and predictions['symmetry_loss'] > 0:
            sym_loss = predictions['symmetry_loss']
            losses['symmetry'] = sym_loss.item()
            loss = loss + self.symmetry_weight * sym_loss

        return loss, losses

    def _to_device(self, batch: Dict) -> Dict:
        """将批次数据移动到设备"""
        return {
            k: v.to(self.device) if torch.is_tensor(v) else v
            for k, v in batch.items()
        }

    def save_checkpoint(self, filepath: str):
        """保存检查点"""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }
        torch.save(checkpoint, filepath)

    def load_checkpoint(self, filepath: str):
        """加载检查点"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        return checkpoint


def main():
    parser = argparse.ArgumentParser(description='Train Crystal EquiformerV2')
    parser.add_argument('--config', type=str, default='configs/crystal_config.yaml',
                       help='Path to config file')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--debug', action='store_true',
                       help='Debug mode (smaller model, fewer epochs)')
    args = parser.parse_args()

    # 加载配置
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Debug模式
    if args.debug:
        config['model']['num_layers'] = 2
        config['model']['sphere_channels'] = 64
        config['training']['epochs'] = 10
        config['training']['batch_size'] = 8

    # 设置随机种子
    set_seed(config.get('seed', 42))

    # 创建输出目录
    output_dir = config.get('output_dir', 'outputs')
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join(output_dir, f"run_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    # 保存配置
    with open(os.path.join(run_dir, 'config.yaml'), 'w') as f:
        yaml.dump(config, f)

    # 初始化wandb
    wandb.init(
        project=config['training'].get('wandb_project', 'crystal-equiformer'),
        entity=config['training'].get('wandb_entity'),
        config=config,
        name=f"run_{timestamp}",
        dir=run_dir
    )

    # 创建数据加载器
    print("Loading data...")
    dataloaders = create_dataloaders(
        train_path=config['data']['train_path'],
        val_path=config['data']['val_path'],
        test_path=config['data'].get('test_path'),
        batch_size=config['training']['batch_size'],
        cutoff_radius=config['data']['cutoff_radius'],
        crystal_type=config['data']['crystal_type'],
        lattice_a=config['data'].get('lattice_a'),
        num_workers=config['training']['num_workers']
    )

    # 创建模型
    print("Creating model...")
    model = CrystalEquiformerV2(
        num_layers=config['model']['num_layers'],
        sphere_channels=config['model']['sphere_channels'],
        attn_hidden_channels=config['model']['attn_hidden_channels'],
        ffn_hidden_channels=config['model']['ffn_hidden_channels'],
        num_heads=config['model']['num_heads'],
        attn_alpha_channels=config['model']['attn_alpha_channels'],
        attn_value_channels=config['model']['attn_value_channels'],
        lmax_list=config['model']['lmax_list'],
        mmax_list=config['model']['mmax_list'],
        crystal_type=config['model']['crystal_type'],
        use_structure_encoding=config['model']['use_structure_encoding'],
        use_shell_aware=config['model']['use_shell_aware'],
        force_enhanced=config['model']['force_enhanced'],
        energy_decompose=config['model']['energy_decompose'],
        symmetry_constrained=config['model']['symmetry_constrained']
    )

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # 创建训练器
    device = config['training'].get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
    trainer = CrystalTrainer(model, config, device)

    # 恢复训练
    if args.resume:
        print(f"Resuming from {args.resume}")
        trainer.load_checkpoint(args.resume)

    # 训练循环
    print("\nStarting training...")
    for epoch in range(trainer.current_epoch, config['training']['epochs']):
        trainer.current_epoch = epoch

        # 训练
        train_metrics = trainer.train_epoch(dataloaders['train'], epoch)

        # 验证
        val_metrics = trainer.evaluate(dataloaders['val'])

        # 记录
        wandb.log({
            'train/loss': train_metrics['loss'],
            'train/energy_mae': train_metrics['energy_mae'],
            'train/force_mae': train_metrics['force_mae'],
            'val/loss': val_metrics['loss'],
            'val/energy_mae': val_metrics['energy_mae'],
            'val/force_mae': val_metrics['force_mae'],
            'lr': train_metrics['lr'],
            'epoch': epoch
        })

        # 打印结果
        print(f"\nEpoch {epoch:3d} | "
              f"Train Loss: {train_metrics['loss']:.4f} | "
              f"Train E MAE: {train_metrics['energy_mae']:.4f} | "
              f"Train F MAE: {train_metrics['force_mae']:.4f}")
        print(f"           | "
              f"Val Loss: {val_metrics['loss']:.4f} | "
              f"Val E MAE: {val_metrics['energy_mae']:.4f} | "
              f"Val F MAE: {val_metrics['force_mae']:.4f}")

        # 保存最佳模型
        if val_metrics['loss'] < trainer.best_val_loss:
            trainer.best_val_loss = val_metrics['loss']
            trainer.best_epoch = epoch
            trainer.save_checkpoint(os.path.join(run_dir, 'best_model.pt'))
            print(f"✓ Saved best model with val_loss: {trainer.best_val_loss:.4f}")

        # 定期保存
        if epoch % config['training']['save_interval'] == 0:
            trainer.save_checkpoint(os.path.join(run_dir, f'checkpoint_epoch_{epoch}.pt'))

    # 测试
    if 'test' in dataloaders:
        print("\nEvaluating on test set...")
        test_metrics = trainer.evaluate(dataloaders['test'])
        print(f"Test Loss: {test_metrics['loss']:.4f} | "
              f"Test E MAE: {test_metrics['energy_mae']:.4f} | "
              f"Test F MAE: {test_metrics['force_mae']:.4f}")

        wandb.log({
            'test/loss': test_metrics['loss'],
            'test/energy_mae': test_metrics['energy_mae'],
            'test/force_mae': test_metrics['force_mae']
        })

    print(f"\nTraining completed! Best val_loss: {trainer.best_val_loss:.4f} at epoch {trainer.best_epoch}")
    wandb.finish()


if __name__ == '__main__':
    main()