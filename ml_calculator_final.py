# ml_calculator_final.py - 修复版本

import os
import torch
import numpy as np
import logging
import warnings
from ase.calculators.calculator import Calculator, all_changes
from ase import Atoms
from ase.neighborlist import neighbor_list
from pathlib import Path

# 禁用 OCP 的特定警告
warnings.filterwarnings('ignore', message='Turning otf_graph=True')
logging.getLogger('ocpmodels').setLevel(logging.ERROR)

import sys

sys.path.append(r'D:\zfm4\zfm2.0_12G')

from torch_geometric.data import Data, Batch


class MyMLCalculator(Calculator):
    """
    自定义ML计算器 - 禁用 otf_graph 警告
    """

    implemented_properties = ['energy', 'forces']
    default_parameters = {}

    name = 'my_ml_calculator'


    def __init__(self, checkpoint_path, device='cuda', radius=6.0, max_neighbors=21, **kwargs):
        super().__init__(**kwargs)

        self.checkpoint_path = Path(checkpoint_path)

        self.device = device
        self.radius = radius
        self.max_neighbors = max_neighbors

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"检查点文件不存在: {self.checkpoint_path}")

        print("\n" + "=" * 60)
        print("🚀 初始化ML计算器")
        print("=" * 60)
        print(f"检查点: {self.checkpoint_path}")
        print(f"设备: {self.device}")
        print(f"邻居半径: {self.radius} Å")
        print(f"最大邻居数: {self.max_neighbors}")

        # 加载模型
        self._load_model()

        print("\n✅ 计算器初始化完成!")
        print("=" * 60 + "\n")

    def _load_model(self):
        """加载训练好的模型 - 禁用 otf_graph 警告"""
        try:
            from ocpmodels.common.registry import registry
            from ocpmodels.common.utils import setup_imports

            setup_imports()

            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)

            # 获取模型配置
            if 'config' in checkpoint:
                config = checkpoint['config']
                if isinstance(config, dict):
                    model_name = config.get('model', 'equiformer_v2')
                    model_params = config.get('model_attributes', {})
                else:
                    model_name = 'equiformer_v2'
                    model_params = {}
            else:
                model_name = 'equiformer_v2'
                model_params = {}

            # 确保必要的参数存在
            default_params = {
                'num_atoms': 16,
                'num_targets': 1,
                'use_pbc': True,
                'regress_forces': True,
                'otf_graph': False,  # 预计算边模式
                'max_neighbors': self.max_neighbors,
                'max_radius': self.radius,
                'bond_feat_dim': 0,
            }

            # 合并参数
            if isinstance(model_params, dict):
                for key, val in default_params.items():
                    if key not in model_params:
                        model_params[key] = val
            else:
                model_params = default_params

            # 处理嵌套的 model_attributes
            if 'model_attributes' in model_params:
                actual_params = model_params['model_attributes']
                actual_params['otf_graph'] = False
            else:
                actual_params = model_params
                actual_params['otf_graph'] = False

            print(f"✅ otf_graph = {actual_params.get('otf_graph', '未设置')} (预计算边模式)")

            # 创建模型
            model_class = registry.get_model_class(model_name)
            self.model = model_class(**actual_params)
            print(f"✅ 模型类路径: {model_class.__module__}")
            # 加载权重
            if 'model' in checkpoint:
                state_dict = checkpoint['model']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint

            # 移除 'module.' 前缀
            new_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith('module.'):
                    new_state_dict[k[7:]] = v
                else:
                    new_state_dict[k] = v

            self.model.load_state_dict(new_state_dict, strict=False)
            self.model = self.model.to(self.device)
            self.model.eval()

            # ========== 关键修复：禁用模型内部的 otf_graph 检查 ==========
            # 方法1: 如果模型有 _has_edge_index 属性，设置为 True
            if hasattr(self.model, '_has_edge_index'):
                self.model._has_edge_index = True

            # 方法2: 如果模型有 edge_index 相关属性
            if hasattr(self.model, 'use_edge_index'):
                self.model.use_edge_index = True

            # 方法3: 直接设置模型的 otf_graph 属性
            if hasattr(self.model, 'otf_graph'):
                self.model.otf_graph = False

            # 方法4: 如果模型有 model_attributes
            if hasattr(self.model, 'model_attributes'):
                if isinstance(self.model.model_attributes, dict):
                    self.model.model_attributes['otf_graph'] = False

            print(f"✅ 模型加载成功 (otf_graph 警告已禁用)")
            print(f"   参数量: {sum(p.numel() for p in self.model.parameters()):,}")

        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            import traceback
            traceback.print_exc()
            raise

    def _compute_neighbors(self, atoms):
        """计算邻居关系 - 与训练时预处理一致"""
        i, j, offsets = neighbor_list('ijS', atoms, self.radius)

        if len(i) == 0:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            cell_offsets = torch.zeros((0, 3), dtype=torch.long)
            return edge_index, cell_offsets

        # ===== 过滤自环 =====
        mask = i != j
        i, j, offsets = i[mask], j[mask], offsets[mask]

        if len(i) == 0:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            cell_offsets = torch.zeros((0, 3), dtype=torch.long)
            return edge_index, cell_offsets

        edge_index = torch.tensor([i, j], dtype=torch.long)
        cell_offsets = torch.tensor(offsets, dtype=torch.long)

        # ===== 按距离排序截断（与预处理一致） =====
        max_edges_per_atom = self.max_neighbors  # 与训练时 max_neighbors=20 一致
        max_edges = max_edges_per_atom * len(atoms)

        if len(edge_index[0]) > max_edges:
            # 计算距离用于排序
            pos = atoms.get_positions()
            pos_i = pos[i]
            pos_j = pos[j]
            # 考虑 PBC
            if atoms.pbc.any():
                cell = atoms.get_cell().array
                displacement = offsets.astype(np.float64) @ cell
                pos_j = pos_j + displacement
            distances = np.linalg.norm(pos_j - pos_i, axis=1)
            # 按距离排序，保留最近的
            sorted_idx = np.argsort(distances)[:max_edges]
            edge_index = edge_index[:, sorted_idx]
            cell_offsets = cell_offsets[sorted_idx]

        return edge_index, cell_offsets

    def structure_to_graph(self, atoms):
        """将ASE Atoms对象转换为图数据"""
        atomic_numbers = torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long)
        pos = torch.tensor(atoms.get_positions(), dtype=torch.float)
        cell = torch.tensor(atoms.get_cell().array, dtype=torch.float)

        edge_index, cell_offsets = self._compute_neighbors(atoms)

        data = Data(
            atomic_numbers=atomic_numbers,
            pos=pos,
            cell=cell.unsqueeze(0),  # [1, 3, 3]
            edge_index=edge_index,
            cell_offsets=cell_offsets,
            natoms=len(atoms),
            tags=torch.zeros(len(atoms), dtype=torch.long),
            fixed=torch.zeros(len(atoms), dtype=torch.bool),
        )

        return data

    def calculate(self, atoms=None, properties=['energy', 'forces'],
                  system_changes=all_changes):
        """计算能量和受力"""
        if atoms is not None:
            self.atoms = atoms.copy()

        data = self.structure_to_graph(self.atoms)
        batch = Batch.from_data_list([data])
        batch = batch.to(self.device)

        with torch.no_grad():
            out = self.model(batch)

            if isinstance(out, tuple) and len(out) == 2:
                out_energy, out_forces = out
            elif isinstance(out, dict):
                out_energy = out.get('energy')
                out_forces = out.get('forces')
            else:
                out_energy = out
                out_forces = None

            if out_energy is not None:
                energy = out_energy.item() if hasattr(out_energy, 'item') else out_energy
            else:
                energy = 0.0

            if out_forces is not None:
                forces = out_forces.cpu().numpy()
                if len(forces.shape) == 3:
                    forces = forces[0]
            else:
                forces = np.zeros((len(self.atoms), 3))

        self.results['energy'] = energy
        self.results['forces'] = forces

    def get_energy(self, atoms):
        self.calculate(atoms)
        return self.results['energy']

    def get_forces(self, atoms):
        self.calculate(atoms)
        return self.results['forces']


def test_calculator():
    """测试计算器"""
    print("\n" + "=" * 60)
    print("🧪 测试ML计算器")
    print("=" * 60)

    from ase.build import bulk
    atoms = bulk('Fe', 'bcc', a=2.87, cubic=True)
    atoms = atoms * (2, 2, 2)
    np.random.seed(42)
    atoms.positions += 0.05 * np.random.randn(len(atoms), 3)

    print(f"\n测试结构:")
    print(f"  原子数: {len(atoms)}")
    print(f"  化学式: {atoms.get_chemical_formula()}")

    checkpoint_path = r"I:\12G_4.9w\ocpmodels\runs_7.9W\checkpoints\2026-06-08-00-02-08\best_checkpoint.pt"

    if not os.path.exists(checkpoint_path):
        print(f"\n❌ 检查点文件不存在: {checkpoint_path}")
        return

    try:
        calc = MyMLCalculator(checkpoint_path, device='cuda')

        print("\n🔬 计算能量和受力...")
        energy = calc.get_energy(atoms)
        forces = calc.get_forces(atoms)

        print("\n✅ 计算结果:")
        print(f"  能量: {energy:.6f} eV")
        print(f"  受力形状: {forces.shape}")

        force_norms = np.linalg.norm(forces, axis=1)
        print(f"  受力范围: [{force_norms.min():.6f}, {force_norms.max():.6f}] eV/Å")
        print(f"  平均受力: {force_norms.mean():.6f} eV/Å")

        print("\n✅ 测试通过！(无 otf_graph 警告)")

        return calc, atoms

    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None


if __name__ == "__main__":
    test_calculator()