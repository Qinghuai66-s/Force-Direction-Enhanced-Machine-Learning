"""
晶体优化版 EquiformerV2 - 完整版
直接继承原版 EquiformerV2_OC20，通过属性注入 BCC 优化
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
import math

from ocpmodels.common.registry import registry

# ===== 使用别名导入 =====
from .equiformer_v2 import EquiformerV2
from .equiformer_v2.so3 import SO3_Embedding


@registry.register_model("crystal_equiformer_v2_final")
class CrystalEquiformerV2Full(EquiformerV2):
    """
    直接继承原版 EquiformerV2_OC20 的完整架构
    通过属性注入 BCC 晶体优化
    """

    def __init__(
            self,
            # ===== 原版所有参数（只保留原版实际需要的） =====
            num_atoms=None,
            bond_feat_dim=0,
            num_targets=1,
            use_pbc=True,
            regress_forces=True,
            otf_graph=True,
            max_neighbors=500,
            max_radius=5.0,
            max_num_elements=90,
            num_layers=12,
            sphere_channels=128,
            attn_hidden_channels=128,
            num_heads=8,
            attn_alpha_channels=32,
            attn_value_channels=16,
            ffn_hidden_channels=512,
            norm_type="rms_norm_sh",
            lmax_list=None,
            mmax_list=None,
            grid_resolution=None,
            num_sphere_samples=128,
            edge_channels=128,
            use_atom_edge_embedding=True,
            share_atom_edge_embedding=False,
            use_m_share_rad=False,
            distance_function="gaussian",
            num_distance_basis=512,
            attn_activation="scaled_silu",
            use_s2_act_attn=False,
            use_attn_renorm=True,
            ffn_activation="scaled_silu",
            use_gate_act=False,
            use_grid_mlp=False,
            use_sep_s2_act=True,
            alpha_drop=0.1,
            drop_path_rate=0.05,
            proj_drop=0.0,
            weight_init="normal",
            enforce_max_neighbors_strictly=True,
            avg_num_nodes=None,
            avg_degree=None,
            use_energy_lin_ref=False,
            load_energy_lin_ref=False,

            # ===== 我们的 BCC 优化参数 =====
            crystal_type="bcc",
            use_structure_encoding=True,
            use_shell_aware=True,
            actinide_enhanced=True,
            actinide_atomic_number=92,
            f_orbital_aware=True,
            symmetry_constrained=True,
            symmetry_loss_weight=0.1,

            **kwargs
    ):
        # ===== 只传原版实际定义的参数 =====
        # 过滤掉 None 值和 BCC 参数
        base_kwargs = {}
        for key in ['num_atoms', 'bond_feat_dim', 'num_targets', 'use_pbc', 'regress_forces',
                     'otf_graph', 'max_neighbors', 'max_radius', 'max_num_elements',
                     'num_layers', 'sphere_channels', 'attn_hidden_channels', 'num_heads',
                     'attn_alpha_channels', 'attn_value_channels', 'ffn_hidden_channels',
                     'norm_type', 'lmax_list', 'mmax_list', 'grid_resolution', 'num_sphere_samples',
                     'edge_channels', 'use_atom_edge_embedding', 'share_atom_edge_embedding',
                     'use_m_share_rad', 'distance_function', 'num_distance_basis',
                     'attn_activation', 'use_s2_act_attn', 'use_attn_renorm', 'ffn_activation',
                     'use_gate_act', 'use_grid_mlp', 'use_sep_s2_act', 'alpha_drop',
                     'drop_path_rate', 'proj_drop', 'weight_init', 'enforce_max_neighbors_strictly',
                     'avg_num_nodes', 'avg_degree', 'use_energy_lin_ref', 'load_energy_lin_ref']:
            val = locals()[key]
            if val is not None:
                base_kwargs[key] = val
        base_kwargs.update({k: v for k, v in kwargs.items() if not k.startswith('_')})

        # 设置默认值
        base_kwargs.setdefault('num_atoms', 16)
        base_kwargs.setdefault('lmax_list', [4])
        base_kwargs.setdefault('mmax_list', [2])

        super().__init__(**base_kwargs)

        # ===== 我们的 BCC 优化模块 =====
        self.crystal_type = crystal_type
        self.use_structure_encoding = use_structure_encoding
        self.use_shell_aware = use_shell_aware
        self.actinide_enhanced = actinide_enhanced
        self.actinide_atomic_number = actinide_atomic_number
        self.f_orbital_aware = f_orbital_aware
        self.symmetry_constrained = symmetry_constrained
        self.symmetry_loss_weight = symmetry_loss_weight

        # BCC 方向编码器
        if self.use_structure_encoding:
            self.direction_encoder = nn.Sequential(
                nn.Linear(1, 32),
                nn.SiLU(),
                nn.Linear(32, num_heads)
            )
            self.register_buffer('bcc_directions', self._get_bcc_directions())

        # 壳层感知
        if self.use_shell_aware:
            self.shell_attention_scale = nn.Parameter(torch.ones(3, num_heads))

        # 锕系元素增强
        if self.actinide_enhanced and self.f_orbital_aware:
            self.actinide_embedding = nn.Embedding(max_num_elements, sphere_channels // 4)
            self.f_orbital_proj = nn.Linear(sphere_channels + sphere_channels // 4, sphere_channels)

        self._symmetry_loss = torch.tensor(0.0)

    def _get_bcc_directions(self):
        """BCC 特征方向（14个）"""
        directions = []
        for x in [-1, 1]:
            for y in [-1, 1]:
                for z in [-1, 1]:
                    vec = torch.tensor([x, y, z], dtype=torch.float32)
                    directions.append(vec / vec.norm())
        for i in range(3):
            for s in [-1, 1]:
                vec = torch.zeros(3)
                vec[i] = s
                directions.append(vec)
        return torch.stack(directions).unique(dim=0)

    def _compute_structure_bias(self, edge_distance_vec):
        """计算 BCC 方向偏置 [E, num_heads]"""
        edge_dir = edge_distance_vec / (edge_distance_vec.norm(dim=-1, keepdim=True) + 1e-8)
        cos_sim = torch.matmul(edge_dir, self.bcc_directions.T)
        max_sim, _ = cos_sim.max(dim=-1)
        return self.direction_encoder(max_sim.unsqueeze(-1))

    def _compute_shell_scale(self, edge_distance, lattice_constant=6.94):
        """计算壳层缩放 [E, num_heads]"""
        d1 = lattice_constant * 0.866
        d2 = lattice_constant
        shell_idx = torch.zeros_like(edge_distance, dtype=torch.long)
        tol = 0.15
        shell_idx[(edge_distance - d1).abs() < d1 * tol] = 1
        shell_idx[(edge_distance - d2).abs() < d2 * tol] = 2
        return self.shell_attention_scale[shell_idx]

    def _extract_lattice_constant(self, data):
        """提取晶格常数"""
        if hasattr(data, 'cell') and data.cell is not None:
            cell = data.cell[0] if data.cell.dim() == 3 else data.cell
            a = cell[0, 0].abs().item()
            return a if a > 0 else 6.94
        return 6.94

    def forward(self, data):
        """
        调用原版 forward，通过属性注入 BCC 优化
        """
        # ===== 原版：natoms 处理 =====
        if not hasattr(data, 'natoms'):
            data.natoms = torch.bincount(data.batch) if hasattr(data, 'batch') else torch.tensor(
                [len(data.atomic_numbers)], device=data.atomic_numbers.device)

        self.batch_size = len(data.natoms)
        self.dtype = data.pos.dtype
        self.device = data.pos.device
        atomic_numbers = data.atomic_numbers.long()
        num_atoms = len(atomic_numbers)

        # ===== 使用预处理数据中的边，不重新生成 =====
        if hasattr(data, 'edge_index') and data.edge_index is not None:
            edge_index = data.edge_index
            src, dst = edge_index
            edge_distance_vec = data.pos[dst] - data.pos[src]
            edge_distance = edge_distance_vec.norm(dim=-1)
            cell_offsets = torch.zeros(edge_index.shape[1], 3, device=data.pos.device)
        else:
            (edge_index, edge_distance, edge_distance_vec, cell_offsets, _, neighbors) = self.generate_graph(
                data, enforce_max_neighbors_strictly=self.enforce_max_neighbors_strictly)

        # ===== 我们的：计算 BCC 偏置 =====
        structure_bias = None
        if self.use_structure_encoding:
            structure_bias = self._compute_structure_bias(edge_distance_vec)

        shell_scale = None
        lattice_constant = self._extract_lattice_constant(data)
        if self.use_shell_aware:
            edge_dist_norm = edge_distance_vec.norm(dim=-1)
            shell_scale = self._compute_shell_scale(edge_dist_norm, lattice_constant)

        # ===== 原版：旋转矩阵 =====
        edge_rot_mat = self._init_edge_rot_mat(data, edge_index, edge_distance_vec)
        for i in range(self.num_resolutions):
            self.SO3_rotation[i].set_wigner(edge_rot_mat)

        # ===== 原版：球谐嵌入 =====
        x = SO3_Embedding(num_atoms, self.lmax_list, self.sphere_channels, self.device, self.dtype)
        offset_res = 0
        offset = 0
        for i in range(self.num_resolutions):
            if self.num_resolutions == 1:
                x.embedding[:, offset_res, :] = self.sphere_embedding(atomic_numbers)
            else:
                x.embedding[:, offset_res, :] = self.sphere_embedding(atomic_numbers)[
                    :, offset:offset + self.sphere_channels]
            offset += self.sphere_channels
            offset_res += int((self.lmax_list[i] + 1) ** 2)

        # ===== 锕系元素增强 =====
        if self.actinide_enhanced and self.f_orbital_aware:
            is_actinide = (atomic_numbers >= 89) & (atomic_numbers <= 103)
            if is_actinide.any():
                actinide_emb = self.actinide_embedding(atomic_numbers)
                l0_features = x.embedding[:, 0:1, :]
                enhanced = torch.cat([l0_features, actinide_emb.unsqueeze(1)], dim=-1)
                x.embedding[:, 0:1, :] = self.f_orbital_proj(enhanced.squeeze(1)).unsqueeze(1)

        # ===== 原版：边编码 =====
        edge_distance_feat = self.distance_expansion(edge_distance)
        if self.share_atom_edge_embedding and self.use_atom_edge_embedding:
            source_element = atomic_numbers[edge_index[0]]
            target_element = atomic_numbers[edge_index[1]]
            source_embedding = self.source_embedding(source_element)
            target_embedding = self.target_embedding(target_element)
            edge_distance_feat = torch.cat((edge_distance_feat, source_embedding, target_embedding), dim=1)

        edge_degree = self.edge_degree_embedding(atomic_numbers, edge_distance_feat, edge_index)
        x.embedding = x.embedding + edge_degree.embedding

        # ===== 原版：通过各层（注入偏置） =====
        for i in range(self.num_layers):
            # 通过属性注入偏置到 block.ga
            if structure_bias is not None:
                self.blocks[i].ga._structure_bias = structure_bias
            if shell_scale is not None:
                self.blocks[i].ga._shell_scale = shell_scale

            # 原版调用（不传额外参数）
            x = self.blocks[i](
                x, atomic_numbers, edge_distance_feat, edge_index,
                batch=data.batch,
            )

        # ===== 原版：能量预测 =====
        x.embedding = self.norm(x.embedding)
        node_energy = self.energy_block(x)
        node_energy = node_energy.embedding.narrow(1, 0, 1)
        energy = torch.zeros(len(data.natoms), device=node_energy.device, dtype=node_energy.dtype)
        energy.index_add_(0, data.batch, node_energy.view(-1))
        energy = energy / self.avg_num_nodes

        if self.use_energy_lin_ref and self.load_energy_lin_ref:
            with torch.cuda.amp.autocast(False):
                energy = energy.to(self.energy_lin_ref.dtype).index_add(0, data.batch,
                                                                        self.energy_lin_ref[atomic_numbers])

        # ===== 原版：力预测 =====
        forces = None
        if self.regress_forces:
            forces = self.force_block(x, atomic_numbers, edge_distance_feat, edge_index)
            forces = forces.embedding.narrow(1, 1, 3)
            forces = forces.view(-1, 3)

        # ===== 返回 =====
        if not self.regress_forces:
            return energy
        else:
            return energy, forces

    def get_symmetry_loss(self):
        return self._symmetry_loss