# run_relaxation.py
#!/usr/bin/env python3
"""
完整的结构优化示例 - 集成 ml_calculator_final 和 relax_structure_fixed
使用训练好的EquiformerV2模型进行结构弛豫优化
每个优化任务的结果都放在独立的文件夹中
"""
# 在所有脚本的最开头添加
import warnings
import logging

# 禁用所有 otf_graph 相关警告
warnings.filterwarnings('ignore', message='Turning otf_graph=True')
warnings.filterwarnings('ignore', category=UserWarning)

# 禁用 OCP 的日志输出
logging.getLogger('ocpmodels').setLevel(logging.ERROR)
logging.getLogger('root').setLevel(logging.ERROR)

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
import time
from datetime import datetime
import shutil

# 设置路径
sys.path.append(r'D:\zfm4\zfm2.0_12G')

# 导入模块
from ml_calculator_final import MyMLCalculator
from relax_structure_fixed import StructureRelaxer


def create_test_structure():
    """创建测试结构（16原子BCC铁，带扰动）"""
    from ase.build import bulk
    atoms = bulk('Fe', 'bcc', a=2.87, cubic=True)
    atoms = atoms * (2, 2, 2)  # 2x2x2 超胞 = 16原子

    # 添加随机扰动
    np.random.seed(42)
    atoms.positions += 0.05 * np.random.randn(len(atoms), 3)

    return atoms


def read_structure(file_path):
    """读取结构文件"""
    from ase.io import read
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    return read(file_path)


def get_run_folder_name(base_name, timestamp=True):
    """
    生成运行文件夹名称
    例如: Fe16_20260326_143052
    """
    if timestamp:
        time_str = datetime.now().strftime('%Y%m%d_%H%M%S')
        return f"{base_name}_{time_str}"
    else:
        return base_name


def save_all_results(atoms, results, output_base_dir, run_name, traj_file_path=None):
    """
    保存所有结果到专门的文件夹

    参数:
        atoms: 优化后的结构
        results: 优化结果字典
        output_base_dir: 基础输出目录
        run_name: 本次运行的名称
        traj_file_path: 原始轨迹文件路径（将被移动）

    返回:
        run_dir: 本次运行的文件夹路径
    """
    from ase.io import write

    # 创建本次运行的专属文件夹
    run_dir = Path(output_base_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n📁 创建运行文件夹: {run_dir}")

    # 1. 保存优化后的结构
    write(run_dir / 'relaxed_structure.cif', atoms)
    write(run_dir / 'relaxed_structure.xyz', atoms)

    # 2. 保存能量和受力历史
    import pandas as pd
    df = pd.DataFrame({
        'step': range(len(results['energy_history'])),
        'energy': results['energy_history'],
        'max_force': results['force_history']
    })
    df.to_csv(run_dir / 'relaxation_history.csv', index=False)

    # 3. 处理轨迹文件 - 使用复制后删除的方式，避免文件锁定问题
    if traj_file_path and Path(traj_file_path).exists():
        source_traj = Path(traj_file_path)
        target_traj = run_dir / source_traj.name

        # 先复制文件
        shutil.copy2(str(source_traj), str(target_traj))
        print(f"📁 轨迹文件已复制: {target_traj}")

        # 然后尝试删除原文件（如果失败也不影响结果）
        try:
            source_traj.unlink()
            print(f"🗑️ 已删除临时文件: {source_traj}")
        except Exception as e:
            print(f"⚠️ 无法删除临时文件 {source_traj}: {e}")
            print(f"   请稍后手动删除")

    # 4. 绘制弛豫曲线
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    energy_history = results['energy_history']
    force_history = results['force_history']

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
    ax2.axhline(y=0.02, color='k', linestyle='--', label='Convergence criterion: 0.02 eV/Å')
    ax2.legend()

    plt.tight_layout()
    plt.savefig(run_dir / 'relaxation_curve.png', dpi=150, bbox_inches='tight')
    plt.close()

    # 5. 保存结果摘要
    with open(run_dir / 'summary.txt', 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("结构优化结果摘要\n")
        f.write("=" * 70 + "\n")
        f.write(f"优化时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"运行文件夹: {run_name}\n")
        f.write("-" * 70 + "\n")
        f.write(f"初始能量: {results['initial_energy']:.8f} eV\n")
        f.write(f"最终能量: {results['final_energy']:.8f} eV\n")
        f.write(f"能量变化: {results['energy_change']:.8f} eV\n")
        f.write(f"初始最大受力: {results['initial_fmax']:.6f} eV/Å\n")
        f.write(f"最终最大受力: {results['final_fmax']:.6f} eV/Å\n")
        f.write(f"优化步数: {results['steps']}\n")
        f.write(f"收敛状态: {'是' if results['converged'] else '否'}\n")
        f.write("-" * 70 + "\n")
        f.write("优化参数设置:\n")
        f.write(f"  - 收敛力阈值: 0.02 eV/Å\n")
        f.write(f"  - 最大步数: 600\n")
        f.write(f"  - 最大原子位移: 0.2 Å\n")
        f.write(f"  - 阻尼因子: 1.0\n")
        f.write(f"  - alpha值: 70\n")
        f.write("-" * 70 + "\n")
        f.write("生成的文件:\n")
        f.write(f"  - relaxed_structure.cif\n")
        f.write(f"  - relaxed_structure.xyz\n")
        f.write(f"  - relaxation_history.csv\n")
        f.write(f"  - relaxation_curve.png\n")
        f.write(f"  - final_energy_and_forces.txt\n")  # 新增
        if traj_file_path:
            f.write(f"  - {Path(traj_file_path).name}\n")

    print(f"\n✅ 所有结果已保存到: {run_dir}")
    print(f"   文件列表:")
    for f in sorted(run_dir.iterdir()):
        size = f.stat().st_size / 1024  # KB
        print(f"     - {f.name} ({size:.1f} KB)")

    return run_dir


def batch_relaxation(input_dir, output_base_dir, checkpoint_path, pattern='*.cif'):
    """批量优化多个结构，每个结构一个专属文件夹"""
    import glob

    input_dir = Path(input_dir)
    output_base_dir = Path(output_base_dir)
    output_base_dir.mkdir(parents=True, exist_ok=True)

    # 查找所有结构文件
    structure_files = glob.glob(str(input_dir / pattern), recursive=True)

    print(f"\n🔍 找到 {len(structure_files)} 个结构文件")

    if len(structure_files) == 0:
        print(f"⚠️ 未找到匹配的文件: {pattern}")
        return []

    # 创建优化器 - 使用新的参数设置
    relaxer = StructureRelaxer(
        checkpoint_path=checkpoint_path,
        device='cuda',
        fmax=0.02,          # 收敛力阈值改为 0.02 eV/Å
        max_steps=600,      # 最大步数改为 600
        max_step=0.2,       # 修正参数名：应为 max_step，不是 max_step_size
        memory=50,          # 内存大小
        damping=1.0,        # 阻尼因子
        alpha=70            # alpha值
    )

    all_results = []

    for i, sf in enumerate(structure_files):
        print(f"\n{'=' * 70}")
        print(f"处理 [{i + 1}/{len(structure_files)}]: {Path(sf).name}")
        print(f"{'=' * 70}")

        # 为每个结构创建独立的临时轨迹文件
        temp_traj = Path(f'temp_traj_{i}_{int(time.time())}.traj')

        try:
            # 读取结构
            atoms = read_structure(sf)

            # 生成运行文件夹名称（使用结构文件名）
            base_name = Path(sf).stem
            run_name = get_run_folder_name(base_name, timestamp=True)

            # 提前创建输出目录，以便传入 relax 方法保存最终信息
            run_dir = Path(output_base_dir) / run_name
            run_dir.mkdir(parents=True, exist_ok=True)

            # 执行优化，传入 output_dir 以便在优化完成时保存最终能量和力
            relaxed_atoms, results = relaxer.relax(
                atoms,
                trajectory_file=str(temp_traj),
                verbose=True,
                output_dir=str(run_dir)  # 新增：传入输出目录
            )

            # 保存所有结果到专属文件夹（这里其实 run_dir 已经创建，函数内部会复用）
            run_dir = save_all_results(
                relaxed_atoms,
                results,
                output_base_dir,
                run_name,
                traj_file_path=temp_traj
            )

            all_results.append({
                'file': Path(sf).name,
                'run_folder': str(run_dir),
                'initial_energy': results['initial_energy'],
                'final_energy': results['final_energy'],
                'energy_change': results['energy_change'],
                'steps': results['steps'],
                'final_fmax': results['final_fmax'],
                'converged': results['converged']
            })

            print(f"✅ 完成: {run_name}")

        except Exception as e:
            print(f"❌ 失败: {e}")
            all_results.append({
                'file': Path(sf).name,
                'error': str(e),
                'converged': False
            })
            # 清理临时文件
            if temp_traj.exists():
                try:
                    temp_traj.unlink()
                except:
                    pass

    # 保存批量汇总结果
    import pandas as pd
    df = pd.DataFrame(all_results)
    df.to_csv(output_base_dir / 'batch_summary.csv', index=False, encoding='utf-8')

    print(f"\n📊 批量优化完成！")
    print(f"📁 所有结果保存在: {output_base_dir}")
    print(f"📄 汇总文件: {output_base_dir / 'batch_summary.csv'}")

    # 统计
    if 'converged' in df.columns:
        converged_count = df['converged'].sum()
        print(f"\n统计: {converged_count}/{len(structure_files)} 个结构收敛")

    return all_results


def main():
    parser = argparse.ArgumentParser(description='使用ML力场进行结构优化')
    parser.add_argument('--input', '-i', type=str,
                        help='输入结构文件 (.cif, .xyz, .poscar) 或目录')
    parser.add_argument('--output', '-o', type=str, default='relaxation_results',
                        help='输出基础目录 (默认: relaxation_results)')
    parser.add_argument('--name', '-n', type=str, default=None,
                        help='运行名称 (默认: 结构名_时间戳)')
    parser.add_argument('--checkpoint', '-c', type=str,
                        default=r'I:\12G_4.9w\ocpmodels\runs_7.9W\checkpoints\2026-06-08-00-02-08\best_checkpoint.pt',
                        help='模型检查点路径')
    parser.add_argument('--fmax', type=float, default=0.02,
                        help='收敛力阈值 (eV/Å), 默认: 0.02')
    parser.add_argument('--steps', type=int, default=600,
                        help='最大优化步数, 默认: 600')
    parser.add_argument('--max-step-size', type=float, default=0.2,
                        help='最大原子位移 (Å), 默认: 0.2')
    parser.add_argument('--memory', type=int, default=50,
                        help='内存大小, 默认: 50')
    parser.add_argument('--damping', type=float, default=1.0,
                        help='阻尼因子, 默认: 1.0')
    parser.add_argument('--alpha', type=float, default=70,
                        help='alpha值, 默认: 70')
    parser.add_argument('--batch', action='store_true',
                        help='批量模式 (输入为目录)')
    parser.add_argument('--test', action='store_true',
                        help='运行测试模式 (使用Fe BCC结构)')
    parser.add_argument('--compare', action='store_true',
                        help='比较模式 (对同一结构进行多次优化对比)')

    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("🚀 结构优化主程序")
    print("=" * 70)
    print(f"检查点: {args.checkpoint}")
    print(f"收敛标准: {args.fmax} eV/Å")
    print(f"最大步数: {args.steps}")
    print(f"最大原子位移: {args.max_step_size} Å")
    print(f"内存大小: {args.memory}")
    print(f"阻尼因子: {args.damping}")
    print(f"alpha值: {args.alpha}")
    print(f"输出基础目录: {args.output}")
    print("=" * 70)

    # 检查检查点文件
    if not os.path.exists(args.checkpoint):
        print(f"\n❌ 检查点文件不存在: {args.checkpoint}")
        return

    # 测试模式
    if args.test:
        print("\n🧪 运行测试模式...")
        atoms = create_test_structure()

        relaxer = StructureRelaxer(
            checkpoint_path=args.checkpoint,
            device='cuda',
            fmax=args.fmax,
            max_steps=args.steps,
            max_step=args.max_step_size,  # 注意参数名应为 max_step，这里保留兼容
            memory=args.memory,
            damping=args.damping,
            alpha=args.alpha
        )

        # 生成运行名称
        if args.name:
            run_name = args.name
        else:
            run_name = get_run_folder_name('test', timestamp=True)

        print(f"\n📁 运行文件夹: {run_name}")

        # 临时轨迹文件
        temp_traj = Path(f'temp_test_traj_{int(time.time())}.traj')

        # 提前创建输出目录
        run_dir = Path(args.output) / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

        # 执行优化，传入 output_dir
        relaxed_atoms, results = relaxer.relax(
            atoms,
            trajectory_file=str(temp_traj),
            verbose=True,
            output_dir=str(run_dir)
        )

        # 保存所有结果到专属文件夹
        run_dir = save_all_results(
            relaxed_atoms,
            results,
            args.output,
            run_name,
            traj_file_path=temp_traj
        )

        print(f"\n✅ 测试完成！")
        print(f"📁 所有结果保存在: {run_dir}")
        return

    # 比较模式
    if args.compare:
        print("\n📊 运行比较模式...")
        atoms = create_test_structure()

        # 创建比较模式的专属文件夹
        compare_dir = Path(args.output) / get_run_folder_name('comparison', timestamp=True)
        compare_dir.mkdir(parents=True, exist_ok=True)

        results_list = []
        labels = []

        # 使用不同收敛标准
        for fmax in [0.05, 0.03, 0.02]:
            print(f"\n优化 (fmax={fmax} eV/Å)...")
            relaxer = StructureRelaxer(
                checkpoint_path=args.checkpoint,
                device='cuda',
                fmax=fmax,
                max_steps=args.steps,
                max_step=args.max_step_size,
                memory=args.memory,
                damping=args.damping,
                alpha=args.alpha
            )
            # 使用不同的临时文件
            temp_traj = Path(f'temp_compare_{fmax}_{int(time.time())}.traj')
            # 创建子目录用于保存每次优化的结果
            sub_dir = compare_dir / f'fmax_{fmax}'
            sub_dir.mkdir(exist_ok=True)
            _, results = relaxer.relax(atoms.copy(), trajectory_file=str(temp_traj), verbose=False,
                                       output_dir=str(sub_dir))
            results_list.append(results)
            labels.append(f'fmax={fmax}')
            # 清理临时文件
            if temp_traj.exists():
                try:
                    temp_traj.unlink()
                except:
                    pass

        # 绘制对比图
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        colors = ['blue', 'red', 'green']

        for i, (results, label) in enumerate(zip(results_list, labels)):
            color = colors[i % len(colors)]
            ax1.plot(results['energy_history'], color=color, linewidth=2, label=label)
            ax2.plot(results['force_history'], color=color, linewidth=2, label=label)

        ax1.set_xlabel('优化步数')
        ax1.set_ylabel('能量 (eV)')
        ax1.set_title('能量变化对比')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.set_xlabel('优化步数')
        ax2.set_ylabel('最大受力 (eV/Å)')
        ax2.set_title('受力变化对比')
        ax2.axhline(y=0.02, color='k', linestyle='--', label='收敛标准: 0.02 eV/Å')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(compare_dir / 'comparison.png', dpi=150)
        plt.show()

        print(f"\n✅ 比较完成！")
        print(f"📁 对比图保存在: {compare_dir / 'comparison.png'}")
        return

    # 单文件模式
    if args.input and os.path.isfile(args.input):
        print(f"\n📁 读取结构文件: {args.input}")
        atoms = read_structure(args.input)

        relaxer = StructureRelaxer(
            checkpoint_path=args.checkpoint,
            device='cuda',
            fmax=args.fmax,
            max_steps=args.steps,
            max_step=args.max_step_size,
            memory=args.memory,
            damping=args.damping,
            alpha=args.alpha
        )

        # 生成运行名称
        if args.name:
            run_name = args.name
        else:
            base_name = Path(args.input).stem
            run_name = get_run_folder_name(base_name, timestamp=True)

        print(f"\n📁 运行文件夹: {run_name}")

        # 临时轨迹文件
        temp_traj = Path(f'temp_{base_name}_{int(time.time())}.traj')

        # 提前创建输出目录
        run_dir = Path(args.output) / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

        start_time = time.time()
        relaxed_atoms, results = relaxer.relax(
            atoms,
            trajectory_file=str(temp_traj),
            verbose=True,
            output_dir=str(run_dir)
        )
        elapsed_time = time.time() - start_time

        print(f"\n⏱️ 优化耗时: {elapsed_time:.2f} 秒")

        # 保存所有结果到专属文件夹
        run_dir = save_all_results(
            relaxed_atoms,
            results,
            args.output,
            run_name,
            traj_file_path=temp_traj
        )

        print(f"\n✅ 优化完成！")
        print(f"📁 所有结果保存在: {run_dir}")
        return

    # 批量模式
    if args.batch and args.input and os.path.isdir(args.input):
        print(f"\n📁 批量处理目录: {args.input}")
        batch_relaxation(
            input_dir=args.input,
            output_base_dir=args.output,
            checkpoint_path=args.checkpoint,
            pattern='*.cif'
        )
        return

    # 无有效参数
    print("\n" + "=" * 70)
    print("📖 使用说明")
    print("=" * 70)
    print("\n1. 测试模式:")
    print("   python run_relaxation.py --test")
    print("   # 生成: relaxation_results/test_20260326_143052/")
    print("\n2. 单文件优化:")
    print("   python run_relaxation.py --input structure.cif --output results")
    print("   # 生成: results/structure_20260326_143052/")
    print("\n3. 自定义运行名称:")
    print("   python run_relaxation.py --input structure.cif --name my_optimization")
    print("   # 生成: relaxation_results/my_optimization/")
    print("\n4. 批量优化:")
    print("   python run_relaxation.py --input structures/ --output batch_results --batch")
    print("   # 生成: batch_results/structure1_20260326_143052/, batch_results/structure2_...")
    print("\n5. 比较模式:")
    print("   python run_relaxation.py --compare")
    print("   # 生成: relaxation_results/comparison_20260326_143052/")
    print("\n6. 自定义优化参数:")
    print("   python run_relaxation.py --input structure.cif --fmax 0.02 --steps 600 --max-step-size 0.2")
    print("=" * 70)


if __name__ == "__main__":
    main()