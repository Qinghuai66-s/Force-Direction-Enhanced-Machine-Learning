# relax_structure_fixed.py
"""
结构优化脚本 - 修复版（增加保存最终能量和受力信息）
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from ase import Atoms
from ase.io import read, write, Trajectory
from ase.optimize import BFGS, LBFGS
from ase.constraints import FixAtoms
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

import sys

sys.path.append(r'D:\zfm\fuxian')
from ml_calculator_final import MyMLCalculator


class StructureRelaxer:
    """
    结构优化器 - 基于SurFF MLFF弛豫参数
    """

    def __init__(self, checkpoint_path, device='cuda',
                 fmax=0.02, max_steps=600, max_step=0.2, memory=50,
                 damping=1.0, alpha=70):
        """
        初始化优化器

        参数:
            checkpoint_path: 模型检查点路径
            device: 计算设备 ('cuda' 或 'cpu')
            fmax: 收敛力阈值 (eV/Å)
            max_steps: 最大优化步数
            max_step: 最大原子位移 (Å)
            memory: 内存大小（用于LBFGS优化器）
            damping: 阻尼因子
            alpha: alpha值
        """
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device
        self.fmax = fmax
        self.max_steps = max_steps
        self.max_step = max_step
        self.memory = memory
        self.damping = damping
        self.alpha = alpha

        # 加载计算器
        print("\n" + "=" * 70)
        print("🚀 初始化ML力场计算器")
        print("=" * 70)
        print(f"检查点: {self.checkpoint_path}")
        print(f"设备: {self.device}")
        print(f"收敛标准: Fmax < {self.fmax} eV/Å")
        print(f"最大步数: {self.max_steps}")
        print(f"最大步长: {self.max_step} Å")
        print(f"内存大小: {self.memory}")
        print(f"阻尼因子: {self.damping}")
        print(f"alpha值: {self.alpha}")

        self.calculator = MyMLCalculator(
            str(self.checkpoint_path),
            device=self.device
        )

        print("\n✅ 计算器加载完成")
        print("=" * 70)

    def relax(self, atoms, trajectory_file='relaxation.traj',
              verbose=True, fix_layers=None, output_dir=None):
        """
        执行结构优化 - 修复回调函数问题，并可选保存最终能量和受力

        参数:
            output_dir: 字符串或 Path，指定保存最终能量和受力的目录。如果为 None 则不保存。
        """
        # 加载初始结构
        if isinstance(atoms, str):
            print(f"\n📁 读取结构文件: {atoms}")
            atoms = read(atoms)
        elif isinstance(atoms, Atoms):
            atoms = atoms.copy()
        else:
            raise ValueError("atoms参数应为ASE Atoms对象或文件路径")

        # 应用固定层约束
        if fix_layers is not None:
            self._apply_layer_constraint(atoms, fix_layers)

        # 设置计算器
        atoms.calc = self.calculator

        print("\n" + "=" * 70)
        print("🔧 开始结构优化")
        print("=" * 70)
        print(f"原子数: {len(atoms)}")
        print(f"化学式: {atoms.get_chemical_formula()}")
        print(f"晶胞:\n{atoms.cell}")
        print(f"收敛标准: Fmax < {self.fmax} eV/Å")
        print(f"最大步数: {self.max_steps}")
        print(f"最大步长: {self.max_step} Å")

        # 记录历史
        energy_history = []
        force_history = []

        # 初始能量
        initial_energy = atoms.get_potential_energy()
        initial_forces = atoms.get_forces()
        initial_fmax = np.max(np.linalg.norm(initial_forces, axis=1))

        energy_history.append(initial_energy)
        force_history.append(initial_fmax)

        if verbose:
            print("\n" + "-" * 70)
            print(f"初始状态:")
            print(f"  能量: {initial_energy:.8f} eV")
            print(f"  最大受力: {initial_fmax:.6f} eV/Å")
            print(f"  平均受力: {np.mean(np.linalg.norm(initial_forces, axis=1)):.6f} eV/Å")
            print("-" * 70)

        # 创建优化器 - 直接使用LBFGS
        opt = LBFGS(
            atoms,
            trajectory=trajectory_file,
            logfile='optimization.log',
            maxstep=self.max_step,
            memory=self.memory,
            damping=self.damping,
            alpha=self.alpha
        )

        # 定义回调函数 - 使用 attrs 方式而不是 callback 参数
        def attach_callback(opt, atoms, energy_history, force_history, verbose):
            """在优化器上附加回调函数"""
            original_step = opt.step

            def step_with_callback(self, f=None):
                result = original_step(f)
                # 记录当前步的能量和受力
                energy = atoms.get_potential_energy()
                forces = atoms.get_forces()
                fmax = np.max(np.linalg.norm(forces, axis=1))
                fmean = np.mean(np.linalg.norm(forces, axis=1))

                energy_history.append(energy)
                force_history.append(fmax)

                if verbose and len(energy_history) % 10 == 0:
                    print(f"  步 {len(energy_history) - 1:3d}: 能量={energy:.8f} eV, "
                          f"最大受力={fmax:.6f} eV/Å, 平均受力={fmean:.6f} eV/Å")
                return result

            opt.step = step_with_callback.__get__(opt, type(opt))
            return opt

        # 附加回调函数
        opt = attach_callback(opt, atoms, energy_history, force_history, verbose)

        # 执行优化
        try:
            opt.run(fmax=self.fmax, steps=self.max_steps)
        except Exception as e:
            print(f"\n⚠️ 优化过程中出现警告: {e}")

        # 最终结果
        final_energy = atoms.get_potential_energy()
        final_forces = atoms.get_forces()
        final_fmax = np.max(np.linalg.norm(final_forces, axis=1))

        print("\n" + "=" * 70)
        print("✅ 优化完成")
        print("=" * 70)
        print(f"初始能量: {initial_energy:.8f} eV")
        print(f"最终能量: {final_energy:.8f} eV")
        print(f"能量变化: {final_energy - initial_energy:.8f} eV")
        print(f"初始最大受力: {initial_fmax:.6f} eV/Å")
        print(f"最终最大受力: {final_fmax:.6f} eV/Å")
        print(f"总优化步数: {len(energy_history) - 1}")
        print(f"轨迹文件: {trajectory_file}")

        if final_fmax <= self.fmax:
            print(f"\n✅ 成功收敛! 最大受力 {final_fmax:.6f} eV/Å ≤ {self.fmax} eV/Å")
        else:
            print(f"\n⚠️ 未完全收敛! 最大受力 {final_fmax:.6f} eV/Å > {self.fmax} eV/Å")

        # ===== 新增：保存最终能量和受力信息 =====
        if output_dir is not None:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            info_file = output_path / 'final_energy_and_forces.txt'

            force_norms = np.linalg.norm(final_forces, axis=1)

            with open(info_file, 'w', encoding='utf-8') as f:
                f.write("=" * 60 + "\n")
                f.write("弛豫最终结果\n")
                f.write("=" * 60 + "\n")
                f.write(f"化学式: {atoms.get_chemical_formula()}\n")
                f.write(f"原子数: {len(atoms)}\n")
                f.write(f"最终能量: {final_energy:.8f} eV\n")
                f.write(f"初始能量: {initial_energy:.8f} eV\n")
                f.write(f"能量变化: {final_energy - initial_energy:.8f} eV\n")
                f.write(f"总优化步数: {len(energy_history) - 1}\n")
                f.write(f"最终最大受力: {final_fmax:.6f} eV/Å\n")
                f.write(f"收敛状态: {'是' if final_fmax <= self.fmax else '否'}\n")
                f.write("-" * 60 + "\n")
                f.write("每个原子的受力 (eV/Å):\n")
                f.write(f"{'原子索引':<10}{'Fx':<15}{'Fy':<15}{'Fz':<15}{'|F|':<15}\n")
                f.write("-" * 60 + "\n")
                for i in range(len(atoms)):
                    f.write(f"{i:<10}{final_forces[i, 0]:<15.6f}{final_forces[i, 1]:<15.6f}"
                            f"{final_forces[i, 2]:<15.6f}{force_norms[i]:<15.6f}\n")

            print(f"📄 最终能量和受力信息已保存: {info_file}")

        results = {
            'initial_energy': initial_energy,
            'final_energy': final_energy,
            'energy_change': final_energy - initial_energy,
            'initial_fmax': initial_fmax,
            'final_fmax': final_fmax,
            'energy_history': energy_history,
            'force_history': force_history,
            'steps': len(energy_history) - 1,
            'converged': final_fmax <= self.fmax,
            'trajectory_file': trajectory_file
        }

        return atoms, results

    def _apply_layer_constraint(self, atoms, fix_layers):
        """应用层约束"""
        positions = atoms.get_positions()
        z_coords = positions[:, 2]
        sorted_indices = np.argsort(z_coords)
        n_atoms = len(atoms)

        fix_indices = []
        bottom_n = min(fix_layers, n_atoms // 3)
        top_n = min(fix_layers, n_atoms // 3)

        for i in range(bottom_n):
            fix_indices.append(sorted_indices[i])
        for i in range(top_n):
            fix_indices.append(sorted_indices[n_atoms - 1 - i])

        if fix_indices:
            constraint = FixAtoms(indices=fix_indices)
            atoms.set_constraint(constraint)
            print(f"📌 已固定 {len(fix_indices)} 个原子")

    def plot_relaxation(self, results, save_path='relaxation_plot.png'):
        """绘制弛豫过程图"""
        energy_history = results['energy_history']
        force_history = results['force_history']

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        ax1.plot(energy_history, 'b-', linewidth=2, marker='o', markersize=3)
        ax1.set_xlabel('step', fontsize=12)
        ax1.set_ylabel('energy (eV)', fontsize=12)
        ax1.set_title('energy_change', fontsize=14)
        ax1.grid(True, alpha=0.3)

        ax2.plot(force_history, 'r-', linewidth=2, marker='s', markersize=3)
        ax2.set_xlabel('step', fontsize=12)
        ax2.set_ylabel('F_max (eV/Å)', fontsize=12)
        ax2.set_title('force_change', fontsize=14)
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=self.fmax, color='k', linestyle='--',
                    label=f'收敛标准: {self.fmax} eV/Å')
        ax2.legend()

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"📊 弛豫曲线已保存: {save_path}")


def test_relaxation():
    """测试结构优化功能"""
    print("\n" + "=" * 70)
    print("🧪 测试结构优化")
    print("=" * 70)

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

    # 测试新的参数
    relaxer = StructureRelaxer(
        checkpoint_path=checkpoint_path,
        device='cuda',
        fmax=0.02,  # 更严格的收敛标准
        max_steps=600,  # 更多步数
        max_step=0.2,  # 更大的最大步长
        memory=50,  # 内存大小
        damping=1.0,  # 阻尼因子
        alpha=70  # alpha值
    )

    # 测试时也传入 output_dir
    relaxed_atoms, results = relaxer.relax(
        atoms,
        trajectory_file='test_relaxation.traj',
        verbose=True,
        output_dir='./test_output'  # 测试输出目录
    )

    relaxer.plot_relaxation(results, save_path='test_relaxation_plot.png')

    write('test_relaxed.cif', relaxed_atoms)
    print(f"\n💾 优化结果已保存")
    print(f"  最终能量: {results['final_energy']:.6f} eV")
    print(f"  最终最大受力: {results['final_fmax']:.6f} eV/Å")


if __name__ == "__main__":
    test_relaxation()