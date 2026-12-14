"""
Copyright (c) Facebook, Inc. and its affiliates.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""
import os
import glob
import bisect
import logging
import pickle
import warnings
from pathlib import Path
from typing import List, TypeVar

import lmdb
import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch
from torch_geometric.data.data import BaseData

from ocpmodels.common.registry import registry
from ocpmodels.common.utils import pyg2_data_transform
from ocpmodels.datasets.target_metadata_guesser import guess_property_metadata

T_co = TypeVar("T_co", covariant=True)


@registry.register_dataset("lmdb")
@registry.register_dataset("single_point_lmdb")
@registry.register_dataset("trajectory_lmdb")
class LmdbDataset(Dataset[T_co]):
    metadata_path: Path
    sharded: bool

    def __init__(self, config):
        super(LmdbDataset, self).__init__()
        self.path = config["src"]

        # 处理不同的路径情况
        db_paths = []

        # 情况1：路径是 .lmdb 文件
        if os.path.isfile(self.path) and self.path.endswith('.lmdb'):
            db_paths = [self.path]

        # 情况2：路径是目录
        elif os.path.isdir(self.path):
            for f in os.listdir(self.path):
                if f.endswith(".lmdb"):
                    full_path = os.path.join(self.path, f)
                    db_paths.append(full_path)

        # 情况3：路径不存在但以 .lmdb 结尾
        elif self.path.endswith('.lmdb'):
            if os.path.exists(self.path):
                db_paths = [self.path]

        # 情况4：使用 glob 查找
        else:
            db_paths = sorted(glob.glob(os.path.join(self.path, "*.lmdb")))

        assert len(db_paths) > 0, f"No LMDBs found in '{self.path}'"

        # 初始化数据集
        self.db_paths = db_paths
        self.num_samples = []
        self.envs = []
        self.lengths = []

        for db_path in db_paths:
            env = self.connect_db(db_path)
            self.envs.append(env)
            with env.begin() as txn:
                num_samples = txn.stat()["entries"]
                self.num_samples.append(num_samples)
                self.lengths.append(num_samples)

        self.cumulative_lengths = np.cumsum(self.lengths)
        self.total_num_samples = sum(self.num_samples)

        # 添加必要的属性
        self.sharded = False
        self.normalize_labels = config.get("normalize_labels", False)
        self.target_mean = config.get("target_mean", 0.0)
        self.target_std = config.get("target_std", 1.0)
        self.grad_target_mean = config.get("grad_target_mean", 0.0)
        self.grad_target_std = config.get("grad_target_std", 1.0)

    def __len__(self):
        return self.total_num_samples

    def __getitem__(self, idx):
        # 找到对应的 LMDB 文件
        db_idx = bisect.bisect_right(self.cumulative_lengths, idx)
        if db_idx > 0:
            local_idx = idx - self.cumulative_lengths[db_idx - 1]
        else:
            local_idx = idx

        env = self.envs[db_idx]

        # 获取当前 LMDB 文件的所有键
        with env.begin() as txn:
            cursor = txn.cursor()
            all_keys = [key for key, _ in cursor]

        if local_idx < len(all_keys):
            key = all_keys[local_idx]
        else:
            raise IndexError(f"Index {local_idx} out of range")

        # 读取数据
        with env.begin() as txn:
            value = txn.get(key)
            if value is None:
                raise KeyError(f"Key {key} not found")
            data = pickle.loads(value)

        # 确保数据是 BaseData 类型
        if not isinstance(data, BaseData):
            if isinstance(data, dict):
                data = BaseData(**data)
            else:
                raise TypeError(f"Expected BaseData, got {type(data)}")

        # 必要的类型转换（最小化）
        if hasattr(data, 'y'):
            if not isinstance(data.y, torch.Tensor):
                data.y = torch.tensor([data.y], dtype=torch.float32)
            elif data.y.dim() == 0:
                data.y = data.y.unsqueeze(0)

        if hasattr(data, 'atomic_numbers') and isinstance(data.atomic_numbers, torch.Tensor):
            data.atomic_numbers = data.atomic_numbers.long()

        if hasattr(data, 'pos') and isinstance(data.pos, torch.Tensor):
            data.pos = data.pos.float()

        if hasattr(data, 'edge_index') and isinstance(data.edge_index, torch.Tensor):
            data.edge_index = data.edge_index.long()

        # 确保 natoms 存在
        if not hasattr(data, 'natoms') and hasattr(data, 'pos'):
            data.natoms = torch.tensor([len(data.pos)], dtype=torch.long)

        return data

    def connect_db(self, db_path, readonly=True, lock=True):
        """连接 LMDB 数据库"""
        import os

        # 如果路径是文件，创建目录
        if os.path.isfile(db_path):
            db_dir = db_path + '_dir'
            if not os.path.exists(db_dir):
                os.makedirs(db_dir, exist_ok=True)
                target_file = os.path.join(db_dir, 'data.mdb')
                if not os.path.exists(target_file):
                    try:
                        os.link(db_path, target_file)
                    except:
                        import shutil
                        shutil.copy2(db_path, target_file)
            db_path = db_dir

        elif not os.path.isdir(db_path):
            os.makedirs(db_path, exist_ok=True)

        env = lmdb.open(
            db_path,
            subdir=True,
            readonly=readonly,
            lock=False,
            readahead=False,
            meminit=False,
            max_readers=1,
        )
        return env

    def close_db(self) -> None:
        """关闭所有数据库连接"""
        import os

        # 检查路径是否是文件（使用 os.path.isfile 而不是 Path.is_file）
        if not os.path.isfile(self.path):
            for env in self.envs:
                env.close()
        else:
            self.env.close()

    def get_metadata(self, num_samples: int = 100):
        example_pyg_data = self.__getitem__(0)

        props = []
        for potential_prop in [
            "y",
            "y_relaxed",
            "stress",
            "stresses",
            "force",
            "forces",
        ]:
            if hasattr(example_pyg_data, potential_prop):
                props.append(potential_prop)

        sample_pyg = [
            self[i]
            for i in np.random.choice(
                self.__len__(), size=(num_samples,), replace=False
            )
        ]
        atoms_lens = [data.natoms for data in sample_pyg]

        metadata = {
            "targets": {
                prop: guess_property_metadata(
                    atoms_lens, [getattr(data, prop) for data in sample_pyg]
                )
                for prop in props
            }
        }

        return metadata


class SinglePointLmdbDataset(LmdbDataset[BaseData]):
    def __init__(self, config, transform=None) -> None:
        super(SinglePointLmdbDataset, self).__init__(config, transform)
        warnings.warn(
            "SinglePointLmdbDataset is deprecated and will be removed in the future."
            "Please use 'LmdbDataset' instead.",
            stacklevel=3,
        )


class TrajectoryLmdbDataset(LmdbDataset[BaseData]):
    def __init__(self, config, transform=None) -> None:
        super(TrajectoryLmdbDataset, self).__init__(config, transform)
        warnings.warn(
            "TrajectoryLmdbDataset is deprecated and will be removed in the future."
            "Please use 'LmdbDataset' instead.",
            stacklevel=3,
        )


def data_list_collater(
        data_list: List[BaseData], otf_graph: bool = False
) -> BaseData:
    # 快速过滤有效数据
    valid_data = [d for d in data_list if isinstance(d, BaseData)]

    if len(valid_data) == 0:
        raise ValueError("No valid data to batch")

    try:
        batch = Batch.from_data_list(valid_data)
    except Exception as e:
        # 如果批处理失败，尝试类型转换后重试
        for data in valid_data:
            if hasattr(data, 'y') and data.y.dim() == 0:
                data.y = data.y.unsqueeze(0)
        batch = Batch.from_data_list(valid_data)

    if not otf_graph:
        try:
            n_neighbors = [data.edge_index.shape[1] for data in valid_data]
            batch.neighbors = torch.tensor(n_neighbors)
        except:
            pass

    return batch