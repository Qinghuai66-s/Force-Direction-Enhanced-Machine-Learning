#!/usr/bin/env python3
"""
批量优化无后缀POSCAR文件的脚本（增加形成能输出）
"""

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
import pandas as pd
from pathlib import Path
import time

# 设置路径
sys.path.append(r'D:\zfm4\zfm2.0_12G')

# 导入模块
from ml_calculator_final import MyMLCalculator
from relax_structure_fixed import StructureRelaxer
from run_relaxation import get_run_folder_name, save_all_results

# ========== 参考能量（单原子基态能量，单位 eV） ==========
REF_ENERGIES = {
    'Zr': -9.034582,
    'U': -11.449407,
    'Ti': -8.307853,
    'Nb': -10.608879,
    'Mo': -11.354197,
    'Au': -3.749931,
}


def batch_relax_simple(input_dir, output_base_dir, checkpoint_path,
                       fmax=0.02, max_steps=600, max_step=0.2,
                       memory=50, damping=1.0, alpha=70):
    """
    批量优化目录中的所有文件（包括无后缀的POSCAR）

    参数:
        input_dir: 输入目录
        output_base_dir: 输出基础目录
        checkpoint_path: 模型检查点路径
        fmax: 收敛力阈值 (eV/Å), 默认 0.02
        max_steps: 最大优化步数, 默认 600
        max_step: 最大原子位移 (Å), 默认 0.2
        memory: 内存大小, 默认 50
        damping: 阻尼因子, 默认 1.0
        alpha: alpha值, 默认 70
    """
    input_dir = Path(input_dir)
    output_base_dir = Path(output_base_dir)
    output_base_dir.mkdir(parents=True, exist_ok=True)

    # 获取目录中的所有文件（排除文件夹）
    all_files = [f for f in input_dir.iterdir() if f.is_file()]

    # 过滤掉常见的非结构文件
    exclude_patterns = ['.py', '.txt', '.log', '.csv', '.png', '.jpg', '.md', '.git', '.traj', '.cif', '.xyz']
    structure_files = []

    for f in all_files:
        # 排除特定后缀的文件
        skip = False
        for pattern in exclude_patterns:
            if f.name.endswith(pattern):
                skip = True
                break
        if not skip:
            structure_files.append(f)

    print(f"\n🔍 找到 {len(structure_files)} 个结构文件:")
    for f in structure_files:
        # 尝试读取第一行判断是否是POSCAR
        try:
            with open(f, 'r') as fp:
                first_line = fp.readline().strip()
                # 判断是否是POSCAR格式
                if first_line.replace('.', '').replace('-', '').isdigit() or (first_line and first_line[0].isalpha()):
                    print(f"   ✅ {f.name} (POSCAR格式)")
                else:
                    print(f"   ⚠️ {f.name} (格式未知)")
        except:
            print(f"   ⚠️ {f.name} (无法读取)")

    if len(structure_files) == 0:
        print(f"⚠️ 未找到任何文件")
        return []

    # 创建优化器 - 使用正确的参数名称
    print(f"\n🚀 初始化优化器...")
    print(f"   优化参数:")
    print(f"   - 收敛力阈值: {fmax} eV/Å")
    print(f"   - 最大步数: {max_steps}")
    print(f"   - 最大原子位移: {max_step} Å")
    print(f"   - 内存大小: {memory}")
    print(f"   - 阻尼因子: {damping}")
    print(f"   - alpha值: {alpha}")

    relaxer = StructureRelaxer(
        checkpoint_path=checkpoint_path,
        device='cuda',
        fmax=fmax,
        max_steps=max_steps,
        max_step=max_step,
        memory=memory,
        damping=damping,
        alpha=alpha
    )

    all_results = []

    for i, sf in enumerate(structure_files):
        print(f"\n{'=' * 70}")
        print(f"处理 [{i + 1}/{len(structure_files)}]: {sf.name}")
        print(f"{'=' * 70}")

        # 为每个结构创建唯一的临时轨迹文件
        temp_traj = Path(f'temp_{sf.stem}_{int(time.time())}.traj')

        try:
            # 读取POSCAR文件
            from ase.io import read
            atoms = read(str(sf), format='vasp')

            # 显示结构信息
            print(f"\n📊 结构信息:")
            print(f"   原子数: {len(atoms)}")
            print(f"   化学式: {atoms.get_chemical_formula()}")
            print(f"   晶胞:\n{atoms.cell}")

            # 检查原子数
            if len(atoms) != 16:
                print(f"   ⚠️ 警告: 原子数为 {len(atoms)}，但模型训练的是16原子")
                print(f"   继续优化...")

            # 生成运行文件夹名称
            run_name = get_run_folder_name(sf.stem, timestamp=True)

            # 为当前结构创建专属输出目录
            run_dir = output_base_dir / run_name
            run_dir.mkdir(parents=True, exist_ok=True)

            # 执行优化，并将 run_dir 作为 output_dir 传入，以便保存最终能量和受力
            relaxed_atoms, results = relaxer.relax(
                atoms,
                trajectory_file=str(temp_traj),
                verbose=True,
                output_dir=run_dir
            )

            # ===== 计算形成能 =====
            chemical_symbols = relaxed_atoms.get_chemical_symbols()
            composition = {}
            for sym in chemical_symbols:
                composition[sym] = composition.get(sym, 0) + 1

            formation_energy = results['final_energy']
            for elem, count in composition.items():
                if elem in REF_ENERGIES:
                    formation_energy -= count * REF_ENERGIES[elem]
                else:
                    print(f"   ⚠️ 警告: 元素 {elem} 没有参考能量，形成能计算可能不准确")

            results['formation_energy'] = formation_energy
            results['formation_energy_per_atom'] = formation_energy / len(relaxed_atoms)

            # 保存所有其他结果到同一个专属文件夹
            run_dir = save_all_results(
                relaxed_atoms,
                results,
                output_base_dir,
                run_name,
                traj_file_path=temp_traj
            )

            all_results.append({
                'file': sf.name,
                'run_folder': str(run_dir),
                'initial_energy': results['initial_energy'],
                'final_energy': results['final_energy'],
                'energy_change': results['energy_change'],
                'steps': results['steps'],
                'final_fmax': results['final_fmax'],
                'converged': results['converged'],
                'formation_energy': results['formation_energy'],               # 新增
                'formation_energy_per_atom': results['formation_energy_per_atom'], # 新增
            })

            print(f"\n✅ 完成: {run_name}")

        except Exception as e:
            print(f"❌ 处理 {sf.name} 时出错: {e}")
            import traceback
            traceback.print_exc()
            all_results.append({
                'file': sf.name,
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
    df = pd.DataFrame(all_results)

    # 只保存需要的列
    columns_to_save = [
        'file', 'initial_energy', 'final_energy', 'energy_change',
        'steps', 'final_fmax', 'converged',
        'formation_energy', 'formation_energy_per_atom'   # 增加形成能列
    ]
    available_cols = [c for c in columns_to_save if c in df.columns]

    df[available_cols].to_csv(output_base_dir / 'batch_summary.csv', index=False, encoding='utf-8')

    # 同时保存详细结果
    df.to_csv(output_base_dir / 'batch_summary_detailed.csv', index=False, encoding='utf-8')

    print(f"\n{'=' * 70}")
    print("📊 批量优化完成！")
    print(f"{'=' * 70}")
    print(f"📁 所有结果保存在: {output_base_dir}")
    print(f"📄 汇总文件: {output_base_dir / 'batch_summary.csv'}")
    print(f"📄 详细结果: {output_base_dir / 'batch_summary_detailed.csv'}")

    # 统计
    if 'converged' in df.columns:
        converged_count = df['converged'].sum()
        total = len(structure_files)
        print(f"\n📈 统计:")
        print(f"   总结构数: {total}")
        print(f"   收敛结构: {converged_count}")
        if total > 0:
            print(f"   收敛率: {converged_count / total * 100:.1f}%")

        # 计算平均优化步数
        if 'steps' in df.columns and converged_count > 0:
            avg_steps = df[df['converged'] == True]['steps'].mean()
            print(f"   平均优化步数: {avg_steps:.1f}")

    # 显示结果摘要
    print(f"\n📋 结果摘要:")
    print("-" * 70)
    for r in all_results:
        if r.get('converged', False):
            print(f"   ✅ {r['file']}: 能量从 {r['initial_energy']:.4f} 到 {r['final_energy']:.4f} eV, "
                  f"收敛于 {r['steps']} 步, 最终受力 {r['final_fmax']:.4f} eV/Å")
        elif 'error' in r:
            print(f"   ❌ {r['file']}: 失败 - {r['error']}")
        else:
            print(f"   ⚠️ {r['file']}: 未收敛, 最终受力 {r.get('final_fmax', 0):.4f} eV/Å")

    return all_results


def main():
    import argparse

    parser = argparse.ArgumentParser(description='批量优化POSCAR文件（无后缀）')
    parser.add_argument('--input', '-i', type=str, required=True,
                        help='包含POSCAR文件的目录')
    parser.add_argument('--output', '-o', type=str, default='poscar_relaxed',
                        help='输出基础目录 (默认: poscar_relaxed)')
    parser.add_argument('--checkpoint', '-c', type=str,
                        default=r'I:\12G_4.9w\ocpmodels\runs_7.9W\checkpoints\2026-06-08-00-02-08\best_checkpoint.pt',
                        help='模型检查点路径')
    parser.add_argument('--fmax', type=float, default=0.02,
                        help='收敛力阈值 (eV/Å), 默认: 0.02')
    parser.add_argument('--steps', type=int, default=600,
                        help='最大优化步数, 默认: 600')
    parser.add_argument('--max-step', type=float, default=0.2,
                        help='最大原子位移 (Å), 默认: 0.2')
    parser.add_argument('--memory', type=int, default=50,
                        help='内存大小, 默认: 50')
    parser.add_argument('--damping', type=float, default=1.0,
                        help='阻尼因子, 默认: 1.0')
    parser.add_argument('--alpha', type=float, default=70,
                        help='alpha值, 默认: 70')

    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("🚀 POSCAR 批量优化程序（含形成能输出）")
    print("=" * 70)
    print(f"输入目录: {args.input}")
    print(f"输出目录: {args.output}")
    print(f"检查点: {args.checkpoint}")
    print(f"优化参数:")
    print(f"  - 收敛力阈值: {args.fmax} eV/Å")
    print(f"  - 最大步数: {args.steps}")
    print(f"  - 最大原子位移: {args.max_step} Å")
    print(f"  - 内存大小: {args.memory}")
    print(f"  - 阻尼因子: {args.damping}")
    print(f"  - alpha值: {args.alpha}")
    print("=" * 70)

    # 检查输入目录
    if not os.path.exists(args.input):
        print(f"\n❌ 输入目录不存在: {args.input}")
        return

    # 检查检查点文件
    if not os.path.exists(args.checkpoint):
        print(f"\n❌ 检查点文件不存在: {args.checkpoint}")
        return

    # 运行批量优化
    batch_relax_simple(
        input_dir=args.input,
        output_base_dir=args.output,
        checkpoint_path=args.checkpoint,
        fmax=args.fmax,
        max_steps=args.steps,
        max_step=args.max_step,
        memory=args.memory,
        damping=args.damping,
        alpha=args.alpha
    )


if __name__ == "__main__":
    main()