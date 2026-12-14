#!/usr/bin/env python3
"""
将VASP弛豫轨迹转换为图神经网络数据集（LMDB格式）
优化：自动确定最佳截断半径，使配位数达到10-14
支持处理划分好的数据集（train/val/test1/test2）
"""

import os
import lmdb
import pickle
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse
import warnings
import shutil

warnings.filterwarnings('ignore')

from pymatgen.io.vasp import Vasprun
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.neighborlist import neighbor_list

# 导入OCP的预处理模块
import sys

sys.path.append(r'H:\zfm\zfm3')
from ocpmodels.preprocessing import AtomsToGraphs


def vasprun_to_ase_atoms(vasprun_path):
    """将vasprun.xml中的结构转换为ASE Atoms格式"""
    try:
        vasprun = Vasprun(
            str(vasprun_path),
            parse_dos=False,
            parse_eigen=False,
            parse_projected_eigen=False,
            parse_potcar_file=False
        )

        atoms_list = []

        for i, step in enumerate(vasprun.ionic_steps):
            structure = step['structure']

            atoms = Atoms(
                symbols=[site.specie.symbol for site in structure],
                positions=structure.cart_coords,
                cell=structure.lattice.matrix,
                pbc=True
            )

            energy = step['e_fr_energy']
            forces = step['forces']

            calculator = SinglePointCalculator(atoms, energy=energy, forces=forces)
            atoms.calc = calculator
            atoms.set_tags(np.zeros(len(atoms), dtype=int))

            atoms_list.append(atoms)

        return atoms_list, vasprun.converged

    except Exception as e:
        print(f"Error processing {vasprun_path}: {e}")
        return [], False


def find_optimal_radius_for_coordination(atoms, target_coordination=(10, 14)):
    """
    通过扫描找到能达到目标配位数的最佳截断半径
    """
    from ase.neighborlist import neighbor_list

    n_atoms = len(atoms)

    # 扫描半径范围 (2.0 - 4.0 Å)
    radii = np.arange(2.0, 4.1, 0.05)

    results = []
    for radius in radii:
        i, j = neighbor_list('ij', atoms, radius)
        n_edges = len(i)
        avg_coordination = n_edges / n_atoms
        results.append((radius, avg_coordination))

        # 检查是否在目标范围内
        if target_coordination[0] <= avg_coordination <= target_coordination[1]:
            print(f"   ✅ 半径 {radius:.2f} Å → 配位数 {avg_coordination:.1f}")
            return radius, avg_coordination

    # 如果没找到精确匹配，找最接近的
    best_radius = min(results, key=lambda x: abs(x[1] - np.mean(target_coordination)))
    print(f"   ⚠️ 未找到精确匹配，使用最接近半径: {best_radius[0]:.2f} Å → 配位数 {best_radius[1]:.1f}")
    return best_radius[0], best_radius[1]


def analyze_and_optimize_radius(sample_structures, target_coordination=(10, 14)):
    """
    分析采样结构，确定最佳截断半径
    """
    print(f"\n🔍 分析 {len(sample_structures)} 个采样结构...")
    print(f"   目标配位数: {target_coordination[0]}-{target_coordination[1]}")
    print("-" * 50)

    all_radii = []
    all_coordinations = []

    for i, atoms in enumerate(sample_structures):
        print(f"\n   结构 {i + 1}:")
        opt_radius, avg_cn = find_optimal_radius_for_coordination(atoms, target_coordination)
        all_radii.append(opt_radius)
        all_coordinations.append(avg_cn)

    # 统计结果
    median_radius = np.median(all_radii)
    mean_radius = np.mean(all_radii)
    std_radius = np.std(all_radii)

    print("\n" + "=" * 50)
    print("📊 采样分析结果:")
    print(f"   半径范围: {min(all_radii):.2f} - {max(all_radii):.2f} Å")
    print(f"   半径均值: {mean_radius:.2f} ± {std_radius:.2f} Å")
    print(f"   半径中位数: {median_radius:.2f} Å")
    print(f"   配位数范围: {min(all_coordinations):.1f} - {max(all_coordinations):.1f}")
    print(f"   配位数均值: {np.mean(all_coordinations):.1f}")

    # 推荐使用中位数（更稳健）
    recommended_radius = median_radius

    # 检查是否在合理范围
    if recommended_radius < 2.5:
        print(f"\n⚠️ 推荐半径 {recommended_radius:.2f} Å 偏小，建议使用 2.6 Å")
        recommended_radius = 2.6
    elif recommended_radius > 3.8:
        print(f"\n⚠️ 推荐半径 {recommended_radius:.2f} Å 偏大，建议使用 3.5 Å")
        recommended_radius = 3.5

    print(f"\n🎯 推荐截断半径: {recommended_radius:.2f} Å")
    print("=" * 50)

    return recommended_radius, {
        'mean': mean_radius,
        'std': std_radius,
        'median': median_radius,
        'coordinations': all_coordinations
    }


def process_single_dataset(
        root_dir,
        output_path,
        max_neigh=20,
        radius=None,
        get_edges=True,
        target_coordination=(10, 14),
        sample_size=10,
        dataset_name="dataset"
):
    """
    处理单个数据集文件夹并创建LMDB文件
    """
    root_path = Path(root_dir)
    output_path = Path(output_path)

    # 确保输出目录存在
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"🚀 处理数据集: {dataset_name}")
    print(f"{'=' * 60}")
    print(f"📁 根目录: {root_path}")
    print(f"📄 输出文件: {output_path}")
    print(f"🎯 目标配位数: {target_coordination[0]}-{target_coordination[1]}")
    print('=' * 60)

    # 确保根目录存在
    if not root_path.exists():
        print(f"❌ 错误: 根目录不存在 - {root_path}")
        return False

    # 查找所有包含vasprun.xml的文件夹
    print(f"\n🔍 正在扫描目录: {root_path}")
    valid_dirs = []

    for subdir in root_path.iterdir():
        if subdir.is_dir():
            vasprun_file = subdir / 'vasprun.xml'
            if vasprun_file.exists():
                valid_dirs.append((subdir.name, vasprun_file))

    # 也检查直接包含vasprun.xml的情况
    if not valid_dirs and (root_path / 'vasprun.xml').exists():
        valid_dirs.append((root_path.name, root_path / 'vasprun.xml'))

    print(f"\n📊 找到 {len(valid_dirs)} 个包含 vasprun.xml 的文件夹")

    if len(valid_dirs) == 0:
        print("❌ 错误: 没有找到任何 vasprun.xml 文件！")
        return False

    # ========== 自动确定最佳截断半径 ==========
    if radius is None:
        print(f"\n🔧 自动确定最佳截断半径...")
        print(f"   采样结构数: {min(sample_size, len(valid_dirs))}")

        sample_structures = []
        for folder_id, vasprun_path in valid_dirs[:sample_size]:
            atoms_list, _ = vasprun_to_ase_atoms(vasprun_path)
            if atoms_list:
                sample_structures.append(atoms_list[0])

        if sample_structures:
            optimal_radius, stats = analyze_and_optimize_radius(sample_structures, target_coordination)
            radius = optimal_radius
        else:
            print(f"⚠️ 无法采样，使用默认半径: 3.0 Å")
            radius = 3.0
    else:
        print(f"\n📌 使用指定半径: {radius} Å")

    # 根据半径调整最大邻居数
    if max_neigh == 20:  # 使用默认值时自动调整
        max_neigh = int(target_coordination[1] * 1.5)
        print(f"📌 自动设置最大邻居数: {max_neigh}")

    print(f"\n📌 最终参数:")
    print(f"   截断半径: {radius:.2f} Å")
    print(f"   最大邻居数: {max_neigh}")

    # 初始化AtomsToGraphs转换器
    a2g = AtomsToGraphs(
        max_neigh=max_neigh,
        radius=radius,
        r_energy=True,
        r_forces=True,
        r_distances=False,
        r_fixed=True,
        r_edges=get_edges,
    )

    # 估算所需空间
    estimated_size = len(valid_dirs) * 30 * 100 * 1024 * 1.5
    if output_path.parent.exists():
        disk_usage = shutil.disk_usage(output_path.parent)
        print(f"\n📊 估算所需空间: {estimated_size / (1024 ** 3):.2f} GB")
        print(f"💾 目标磁盘可用空间: {disk_usage.free / (1024 ** 3):.2f} GB")

        if estimated_size > disk_usage.free:
            map_size = int(disk_usage.free * 0.9)
        else:
            map_size = int(estimated_size)
    else:
        map_size = int(estimated_size)

    # 创建LMDB环境
    print(f"\n💿 创建LMDB数据库: {output_path}")
    env = lmdb.open(
        str(output_path),
        map_size=map_size,
        subdir=False,
        meminit=False,
        map_async=True
    )

    total_samples = 0
    failed_dirs = []
    stats = {
        'total_structures': len(valid_dirs),
        'total_steps': 0,
        'avg_nodes': [],
        'avg_edges': [],
        'avg_neighbors': [],
        'energy_range': [],
    }

    pbar = tqdm(valid_dirs, desc=f"处理 {dataset_name}")

    for folder_id, vasprun_path in pbar:
        try:
            atoms_list, converged = vasprun_to_ase_atoms(vasprun_path)

            if not atoms_list:
                failed_dirs.append(folder_id)
                continue

            for step_idx, atoms in enumerate(atoms_list):
                data = a2g.convert(atoms)

                data.sid = folder_id
                data.fid = step_idx
                data.tags = torch.LongTensor(atoms.get_tags())
                data.converged = converged

                if hasattr(data, 'y') and data.y is not None:
                    if isinstance(data.y, torch.Tensor):
                        stats['energy_range'].append(data.y.item())
                    else:
                        stats['energy_range'].append(data.y)

                if hasattr(data, 'pos'):
                    stats['avg_nodes'].append(len(data.pos))
                if hasattr(data, 'edge_index') and data.edge_index is not None:
                    edge_count = data.edge_index.shape[1]
                    stats['avg_edges'].append(edge_count)
                    avg_neighbor = edge_count / len(data.pos)
                    stats['avg_neighbors'].append(avg_neighbor)

                key = f"{folder_id}_{step_idx:04d}".encode('ascii')

                txn = env.begin(write=True)
                txn.put(key, pickle.dumps(data, protocol=-1))
                txn.commit()

                total_samples += 1
                stats['total_steps'] += 1

            pbar.set_description(f"{dataset_name}: {folder_id} (步数: {len(atoms_list)})")

        except Exception as e:
            print(f"\n❌ 处理 {folder_id} 时出错: {e}")
            failed_dirs.append(folder_id)

    # 保存总样本数
    txn = env.begin(write=True)
    txn.put(b'length', pickle.dumps(total_samples, protocol=-1))
    txn.commit()
    env.sync()
    env.close()

    # 打印统计信息
    print("\n" + "=" * 60)
    print(f"✅ {dataset_name} 处理完成!")
    print("=" * 60)
    print(f"成功处理: {len(valid_dirs) - len(failed_dirs)}/{len(valid_dirs)} 个结构")
    print(f"总样本数: {total_samples}")

    if stats['avg_neighbors']:
        avg_cn = np.mean(stats['avg_neighbors'])
        print(f"\n🔗 实际配位数统计:")
        print(f"   平均配位数: {avg_cn:.2f}")
        print(f"   配位数范围: [{min(stats['avg_neighbors']):.2f}, {max(stats['avg_neighbors']):.2f}]")

        if target_coordination[0] <= avg_cn <= target_coordination[1]:
            print(f"   ✅ 配位数 {avg_cn:.1f} 在目标范围内!")
        else:
            print(f"   ⚠️ 配位数 {avg_cn:.1f} 偏离目标范围")

    if stats['energy_range']:
        print(f"\n⚡ 能量统计 (e_fr_energy):")
        print(f"  范围: [{min(stats['energy_range']):.6f}, {max(stats['energy_range']):.6f}] eV")

    print(f"\n📁 LMDB文件: {output_path}")

    # 保存统计信息到文本文件
    stats_file = output_path.parent / f"{dataset_name}_statistics.txt"
    with open(stats_file, 'w', encoding='utf-8') as f:
        f.write(f"数据集: {dataset_name}\n")
        f.write(f"根目录: {root_path}\n")
        f.write(f"结构数量: {len(valid_dirs)}\n")
        f.write(f"总步数: {total_samples}\n")
        f.write(f"截断半径: {radius:.2f} Å\n")
        f.write(f"最大邻居数: {max_neigh}\n")
        if stats['avg_neighbors']:
            f.write(f"平均配位数: {avg_cn:.2f}\n")
        f.write(f"能量范围: {min(stats['energy_range']):.6f} - {max(stats['energy_range']):.6f} eV\n")

    print(f"📄 统计信息已保存: {stats_file}")

    return True


def process_all_datasets(base_dir, output_dir, **kwargs):
    """
    处理所有数据集文件夹（train, val, test1, test2）
    """
    base_path = Path(base_dir)
    output_path = Path(output_dir)

    # 数据集名称列表
    datasets = ['train', 'val', 'test1', 'test2']

    print("\n" + "=" * 80)
    print("🚀 批量处理所有数据集")
    print("=" * 80)
    print(f"数据根目录: {base_path}")
    print(f"输出根目录: {output_path}")
    print(f"数据集: {', '.join(datasets)}")
    print("=" * 80)

    results = {}

    for dataset_name in datasets:
        dataset_dir = base_path / dataset_name
        if not dataset_dir.exists():
            print(f"\n⚠️ 警告: {dataset_name} 目录不存在，跳过: {dataset_dir}")
            continue

        output_file = output_path / f"{dataset_name}.lmdb"

        # 处理当前数据集
        success = process_single_dataset(
            root_dir=str(dataset_dir),
            output_path=str(output_file),
            dataset_name=dataset_name,
            **kwargs
        )

        results[dataset_name] = success

        print("\n" + "-" * 60)

    # 打印总结
    print("\n" + "=" * 80)
    print("📊 处理总结")
    print("=" * 80)
    for name, success in results.items():
        status = "✅ 成功" if success else "❌ 失败"
        print(f"   {name}: {status}")
    print("=" * 80)

    return results


def main():
    parser = argparse.ArgumentParser(description='将VASP弛豫轨迹转换为图神经网络数据集（支持划分好的数据集）')

    # 输入输出参数
    parser.add_argument('--root', '-r',
                        default=r'H:\zfm\zfm3\dataset\split_datasets',
                        help='包含train/val/test1/test2子文件夹的根目录路径')
    parser.add_argument('--output', '-o',
                        default=r'H:\zfm\zfm3\dataset\split_datasets',
                        help='输出LMDB文件的目录路径')

    # 模型参数
    parser.add_argument('--radius', type=float, default=None,
                        help='手动指定截断半径 (Å)，不指定则自动优化')
    parser.add_argument('--max-neigh', type=int, default=20,
                        help='最大邻居数，默认20')
    parser.add_argument('--target-min', type=int, default=10,
                        help='目标配位数最小值，默认10')
    parser.add_argument('--target-max', type=int, default=14,
                        help='目标配位数最大值，默认14')
    parser.add_argument('--no-edges', action='store_true',
                        help='不预计算边')

    # 其他参数
    parser.add_argument('--sample-size', type=int, default=10,
                        help='自动确定半径时的采样数量，默认10')
    parser.add_argument('--dataset', type=str, default=None,
                        help='只处理指定数据集 (train/val/test1/test2)，不指定则处理全部')

    args = parser.parse_args()

    # 检查根目录是否存在
    if not os.path.exists(args.root):
        print(f"错误: 根目录不存在 - {args.root}")
        return

    # 如果指定了单个数据集
    if args.dataset:
        dataset_dir = os.path.join(args.root, args.dataset)
        output_file = os.path.join(args.output, f"{args.dataset}.lmdb")

        if not os.path.exists(dataset_dir):
            print(f"错误: 数据集目录不存在 - {dataset_dir}")
            return

        process_single_dataset(
            root_dir=dataset_dir,
            output_path=output_file,
            max_neigh=args.max_neigh,
            radius=args.radius,
            get_edges=not args.no_edges,
            target_coordination=(args.target_min, args.target_max),
            sample_size=args.sample_size,
            dataset_name=args.dataset
        )
    else:
        # 处理所有数据集
        process_all_datasets(
            base_dir=args.root,
            output_dir=args.output,
            max_neigh=args.max_neigh,
            radius=args.radius,
            get_edges=not args.no_edges,
            target_coordination=(args.target_min, args.target_max),
            sample_size=args.sample_size
        )


if __name__ == "__main__":
    main()