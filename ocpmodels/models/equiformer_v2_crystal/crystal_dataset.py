"""
晶体数据集处理
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import ase
from ase.io import read
from ase.neighborlist import neighbor_list
import os
from typing import List, Dict, Optional


class CrystalDataset(Dataset):
    """晶体结构数据集"""

    def __init__(
            self,
            data_path: str,
            cutoff_radius: float = 5.0,
            max_neighbors: int = 20,
            crystal_type: str = 'bcc',
            lattice_a: float = None,
    ):
        """
        Args:
            data_path: 数据文件路径（ASE可读格式：.xyz, .traj, .extxyz等）
            cutoff_radius: 截断半径
            max_neighbors: 最大邻居数
            crystal_type: 晶体类型 ('bcc', 'fcc', 'hcp')
            lattice_a: 晶格常数（如果从文件读不到）
        """
        self.cutoff_radius = cutoff_radius
        self.max_neighbors = max_neighbors
        self.crystal_type = crystal_type
        self.lattice_a = lattice_a

        # 读取数据
        self.structures = self._load_data(data_path)
        print(f"Loaded {len(self.structures)} structures")

    def _load_data(self, data_path: str) -> List[ase.Atoms]:
        """加载ASE格式的数据"""
        if os.path.isdir(data_path):
            # 如果是文件夹，读取所有.xyz文件
            structures = []
            for file in os.listdir(data_path):
                if file.endswith('.xyz') or file.endswith('.extxyz'):
                    file_path = os.path.join(data_path, file)
                    structures.extend(read(file_path, index=':'))
        else:
            # 单个文件
            structures = read(data_path, index=':')

        # 如果是单个结构，转为列表
        if isinstance(structures, ase.Atoms):
            structures = [structures]

        return structures

    def _build_graph(self, atoms: ase.Atoms) -> Dict:
        """构建图结构"""

        # 获取原子信息
        positions = torch.FloatTensor(atoms.get_positions())
        atomic_numbers = torch.LongTensor(atoms.get_atomic_numbers())

        # 获取能量和力
        energy = torch.FloatTensor([atoms.get_total_energy()])

        forces = None
        if atoms.has('forces'):
            forces = torch.FloatTensor(atoms.get_forces())

        # 获取晶格参数
        cell = atoms.get_cell()
        if self.lattice_a is not None:
            a = self.lattice_a
        else:
            a = np.linalg.norm(cell[0])  # 假设立方晶系

        # 构建邻居列表
        cutoff = self.cutoff_radius
        if cutoff > a / 2:
            cutoff = a / 2  # 避免包含周期性镜像

        i, j, d = neighbor_list(
            'ijd',
            atoms,
            cutoff=cutoff,
            self_interaction=False
        )

        # 限制最大邻居数
        if len(i) > self.max_neighbors * len(atoms):
            # 如果邻居太多，只保留最近的
            d_sorted_idx = np.argsort(d)
            i = i[d_sorted_idx][:self.max_neighbors * len(atoms)]
            j = j[d_sorted_idx][:self.max_neighbors * len(atoms)]

        edge_index = torch.LongTensor(np.stack([i, j]))

        # 计算边向量和距离
        pos_i = positions[i]
        pos_j = positions[j]
        edge_vectors = pos_j - pos_i
        edge_distance = edge_vectors.norm(dim=-1)

        # 考虑周期性边界条件
        # 这里简化处理，实际应该考虑PBC

        return {
            'atomic_numbers': atomic_numbers,
            'positions': positions,
            'energy': energy,
            'forces': forces,
            'edge_index': edge_index,
            'edge_vectors': edge_vectors,
            'edge_distance': edge_distance,
            'lattice_params': {
                'a': a,
                'crystal_type': self.crystal_type,
            },
            'num_atoms': len(atoms)
        }

    def __len__(self) -> int:
        return len(self.structures)

    def __getitem__(self, idx: int) -> Dict:
        atoms = self.structures[idx]
        return self._build_graph(atoms)


def collate_fn(batch: List[Dict]) -> Dict:
    """批次数据整理函数"""

    # 合并原子级别数据
    atomic_numbers = torch.cat([item['atomic_numbers'] for item in batch])
    positions = torch.cat([item['positions'] for item in batch])

    # 能量（每个结构一个值）
    energy = torch.stack([item['energy'] for item in batch])

    # 力（如果存在）
    forces = None
    if all(item['forces'] is not None for item in batch):
        forces = torch.cat([item['forces'] for item in batch])

    # 构建批次索引
    batch_idx = []
    for i, item in enumerate(batch):
        batch_idx.extend([i] * item['num_atoms'])
    batch_idx = torch.LongTensor(batch_idx)

    # 调整边索引（考虑批次偏移）
    edge_index_list = []
    edge_vectors_list = []
    edge_distance_list = []

    atom_offset = 0
    for i, item in enumerate(batch):
        edge_index = item['edge_index'] + atom_offset
        edge_index_list.append(edge_index)
        edge_vectors_list.append(item['edge_vectors'])
        edge_distance_list.append(item['edge_distance'])
        atom_offset += item['num_atoms']

    edge_index = torch.cat(edge_index_list, dim=1)
    edge_vectors = torch.cat(edge_vectors_list, dim=0)
    edge_distance = torch.cat(edge_distance_list, dim=0)

    # 晶格参数（取第一个，假设批次内结构相同）
    lattice_params = batch[0]['lattice_params']

    return {
        'atomic_numbers': atomic_numbers,
        'positions': positions,
        'energy': energy,
        'forces': forces,
        'edge_index': edge_index,
        'edge_vectors': edge_vectors,
        'edge_distance': edge_distance,
        'batch': batch_idx,
        'lattice_params': lattice_params,
        'num_graphs': len(batch)
    }


def create_dataloaders(
        train_path: str,
        val_path: str,
        test_path: Optional[str] = None,
        batch_size: int = 32,
        cutoff_radius: float = 5.0,
        crystal_type: str = 'bcc',
        lattice_a: float = None,
        num_workers: int = 4,
) -> Dict[str, DataLoader]:
    """创建数据加载器"""

    # 创建数据集
    train_dataset = CrystalDataset(
        train_path,
        cutoff_radius=cutoff_radius,
        crystal_type=crystal_type,
        lattice_a=lattice_a
    )

    val_dataset = CrystalDataset(
        val_path,
        cutoff_radius=cutoff_radius,
        crystal_type=crystal_type,
        lattice_a=lattice_a
    )

    datasets = {
        'train': train_dataset,
        'val': val_dataset
    }

    if test_path:
        test_dataset = CrystalDataset(
            test_path,
            cutoff_radius=cutoff_radius,
            crystal_type=crystal_type,
            lattice_a=lattice_a
        )
        datasets['test'] = test_dataset

    # 创建数据加载器
    dataloaders = {}
    for split, dataset in datasets.items():
        shuffle = (split == 'train')
        dataloaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=collate_fn,
            num_workers=num_workers,
            pin_memory=True
        )

    return dataloaders