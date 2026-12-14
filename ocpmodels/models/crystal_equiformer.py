"""
晶体优化版 EquiformerV2 模型
专注于 BCC 晶体结构，支持任意元素组合（可含大量 U）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, List
import torch_geometric


# ========== 导入注册器 ==========
from ocpmodels.common.registry import registry

# 改为从原版 equiformer_v2 目录导入
from ocpmodels.models.equiformer_v2.so3 import SO3_Embedding, SO3_LinearV2
from ocpmodels.models.equiformer_v2.so2_ops import SO2_Convolution
from ocpmodels.models.equiformer_v2.activation import GateActivation, S2Activation, SeparableS2Activation
from ocpmodels.models.equiformer_v2.layer_norm import get_normalization_layer
from ocpmodels.models.equiformer_v2.radial_function import RadialFunction
from ocpmodels.models.equiformer_v2.drop import EquivariantDropoutArraySphericalHarmonics, GraphDropPath

# ========== 从 models/equiformer_v2 导入 Transformer 块 ==========
from ocpmodels.models.equiformer_v2.transformer_block import (
    SO2EquivariantGraphAttention,
    TransBlockV2,
    FeedForwardNetwork
)

# ========== 注册模型（添加这一行） ==========
@registry.register_model("crystal_equiformer_v2")
class CrystalEquiformerV2(nn.Module):
    """
    晶体优化版 EquiformerV2 - BCC 结构专用

    特性：
    1. BCC 晶体方向编码（体对角线 + 轴向）
    2. 近邻壳层感知（第1近邻、第2近邻、其他）
    3. 力预测增强分支
    4. 原子能量分解
    5. BCC 对称性约束
    6. 锕系元素（U）感知增强（可选）

    适用体系：
    - 任意元素组合的 BCC 结构
    - 特别优化：含大量 U 的 BCC 体系
    """

    def __init__(
        self,
        # ========== OCP 通用参数 ==========
        num_atoms: int = None,
        bond_feat_dim: int = 0,
        num_targets: int = 1,
        use_pbc: bool = True,
        regress_forces: bool = True,
        otf_graph: bool = False,
        max_neighbors: int = 20,
        max_radius: float = 6.0,
        max_num_elements: int = 100,

        # ========== 架构参数 ==========
        num_layers: int = 8,
        sphere_channels: int = 128,
        attn_hidden_channels: int = 64,
        num_heads: int = 8,
        attn_alpha_channels: int = 32,
        attn_value_channels: int = 16,
        ffn_hidden_channels: int = 192,
        lmax_list: List[int] = None,
        mmax_list: List[int] = None,

        # ========== 归一化和激活 ==========
        norm_type: str = "layer_norm_sh",
        use_gate_act: bool = False,
        use_grid_mlp: bool = True,
        use_s2_act_attn: bool = False,
        use_sep_s2_act: bool = True,

        # ========== 距离函数 ==========
        distance_function: str = "bessel",
        num_distance_basis: int = 512,
        edge_channels: int = 128,

        # ========== 边嵌入 ==========
        use_atom_edge_embedding: bool = True,
        share_atom_edge_embedding: bool = False,
        use_m_share_rad: bool = False,

        # ========== Dropout ==========
        alpha_drop: float = 0.1,
        drop_path_rate: float = 0.0,
        proj_drop: float = 0.0,

        # ========== SO(3) 网格 ==========
        grid_resolution: int = 18,
        num_sphere_samples: int = 128,

        # ========== 权重初始化 ==========
        weight_init: str = "uniform",
        enforce_max_neighbors_strictly: bool = True,

        # ========== BCC 晶体优化参数 ==========
        crystal_type: str = "bcc",           # 晶体类型（固定为 bcc）
        use_structure_encoding: bool = True,  # 启用 BCC 方向编码
        use_shell_aware: bool = True,         # 启用壳层感知
        force_enhanced: bool = True,          # 启用增强力预测
        use_attn_renorm: bool = True,         # 注意力重归一化
        energy_decompose: bool = True,        # 原子能量分解
        symmetry_constrained: bool = True,    # BCC 对称性约束
        symmetry_loss_weight: float = 0.1,    # 对称性损失权重
        multi_scale_message_passing: bool = True,  # 多尺度消息传递
        neighbor_shells: List[int] = None,    # 邻居壳层定义

        # ========== 锕系元素（U）增强 ==========
        actinide_enhanced: bool = True,       # 启用 U 元素增强
        actinide_atomic_number: int = 92,     # U 的原子序数
        f_orbital_aware: bool = True,         # f 轨道感知

        # ========== 其他参数 ==========
        **kwargs
    ):
        super().__init__()

        # 处理默认值
        if lmax_list is None:
            lmax_list = [4]
        if mmax_list is None:
            mmax_list = [2]
        if neighbor_shells is None:
            neighbor_shells = [1, 2]

        # ========== 保存配置 ==========
        self.sphere_channels = sphere_channels
        self.regress_forces = regress_forces
        self.crystal_type = crystal_type
        self.use_structure_encoding = use_structure_encoding
        self.use_shell_aware = use_shell_aware
        self.force_enhanced = force_enhanced
        self.energy_decompose = energy_decompose
        self.symmetry_constrained = symmetry_constrained
        self.symmetry_loss_weight = symmetry_loss_weight
        self.num_heads = num_heads
        self.max_radius = max_radius
        self.max_neighbors = max_neighbors
        self.max_num_elements = max_num_elements

        # 锕系增强配置
        self.actinide_enhanced = actinide_enhanced
        self.actinide_atomic_number = actinide_atomic_number
        self.f_orbital_aware = f_orbital_aware

        # ========== 原子嵌入 ==========
        self.atom_embedding = nn.Embedding(max_num_elements, sphere_channels)

        # ========== 锕系元素特殊嵌入（可选） ==========
        if actinide_enhanced:
            # 为锕系元素添加额外的特征通道
            self.actinide_embedding = nn.Embedding(max_num_elements, sphere_channels // 4)
            self.f_orbital_projection = nn.Linear(sphere_channels + sphere_channels // 4, sphere_channels)

        # ========== BCC 晶体方向编码 ==========
        if use_structure_encoding:
            self.direction_encoder = nn.Sequential(
                nn.Linear(1, 32),
                nn.SiLU(),
                nn.Linear(32, num_heads)
            )
            # 注册 BCC 特征方向
            self.register_buffer(
                'bcc_directions',
                self._get_bcc_directions()
            )

        # ========== 壳层感知 ==========
        if use_shell_aware:
            # 壳层数量：第1近邻、第2近邻、其他
            self.num_shells = 3
            self.shell_encoder = nn.Embedding(self.num_shells, sphere_channels)
            self.shell_scale = nn.Parameter(torch.ones(self.num_shells, num_heads))

        # ========== 交互层 ==========
        self.layers = nn.ModuleList([
            BCCAwareTransformerLayer(
                sphere_channels=sphere_channels,
                hidden_channels=attn_hidden_channels,
                num_heads=num_heads,
                use_structure_encoding=use_structure_encoding,
                use_shell_aware=use_shell_aware,
            )
            for _ in range(num_layers)
        ])

        # ========== 能量预测头 ==========
        self.energy_head = nn.Sequential(
            nn.Linear(sphere_channels, ffn_hidden_channels),
            nn.SiLU(),
            nn.Linear(ffn_hidden_channels, ffn_hidden_channels // 2),
            nn.SiLU(),
            nn.Linear(ffn_hidden_channels // 2, num_targets)
        )

        # ========== 力预测头 ==========
        if force_enhanced:
            self.force_head = nn.Sequential(
                nn.Linear(sphere_channels, ffn_hidden_channels),
                nn.SiLU(),
                nn.Linear(ffn_hidden_channels, ffn_hidden_channels // 2),
                nn.SiLU(),
                nn.Linear(ffn_hidden_channels // 2, 3)
            )
        else:
            self.force_head = nn.Linear(sphere_channels, 3)

        # ========== 原子能量分解 ==========
        if energy_decompose:
            self.atomic_energy_head = nn.Sequential(
                nn.Linear(sphere_channels, 64),
                nn.SiLU(),
                nn.Linear(64, 1)
            )
            # 元素基线能量
            self.element_baseline = nn.Parameter(torch.zeros(max_num_elements))

            # 锕系元素特殊基线调整
            if actinide_enhanced:
                self.actinide_baseline_shift = nn.Parameter(torch.zeros(1))

        # ========== 初始化权重 ==========
        self._init_weights(weight_init)

    def _init_weights(self, weight_init: str):
        """初始化权重"""
        if weight_init == "uniform":
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                elif isinstance(module, nn.Embedding):
                    nn.init.uniform_(module.weight, -0.05, 0.05)

    def _get_bcc_directions(self) -> torch.Tensor:
        """
        生成 BCC 结构的特征方向

        BCC 特征方向：
        1. 体对角线方向（8个）：指向最近邻原子
        2. 轴向方向（6个）：指向次近邻原子

        Returns:
            [14, 3] 归一化的方向向量
        """
        directions = []

        # 体对角线方向（8个）
        for x in [-1, 1]:
            for y in [-1, 1]:
                for z in [-1, 1]:
                    vec = torch.tensor([x, y, z], dtype=torch.float32)
                    directions.append(vec / vec.norm())

        # 轴向方向（6个）
        for i in range(3):
            for s in [-1, 1]:
                vec = torch.zeros(3)
                vec[i] = s
                directions.append(vec)

        # 去重并返回
        return torch.stack(directions).unique(dim=0)

    def _compute_structure_bias(self, edge_vectors: torch.Tensor) -> torch.Tensor:
        """
        计算边方向与 BCC 特征方向的相似度偏置

        Args:
            edge_vectors: [E, 3] 边向量

        Returns:
            [E, num_heads] 注意力偏置
        """
        # 归一化边向量
        edge_dir = edge_vectors / (edge_vectors.norm(dim=-1, keepdim=True) + 1e-8)

        # 计算与 BCC 特征方向的余弦相似度
        cos_sim = torch.matmul(edge_dir, self.bcc_directions.T)  # [E, num_directions]

        # 取最大相似度
        max_sim, _ = cos_sim.max(dim=-1)  # [E]

        # 通过编码器生成注意力偏置
        bias = self.direction_encoder(max_sim.unsqueeze(-1))  # [E, num_heads]

        return bias

    def _compute_shell_info(
        self,
        edge_distance: torch.Tensor,
        lattice_constant: float
    ) -> tuple:
        """
        根据边距离计算壳层信息

        BCC 壳层定义：
        - 壳层 1：第1近邻，距离 = a * √3/2 ≈ 0.866a
        - 壳层 2：第2近邻，距离 = a
        - 壳层 0：其他距离

        Args:
            edge_distance: [E] 边距离
            lattice_constant: 晶格常数 a

        Returns:
            shell_idx: [E] 壳层索引
            shell_emb: [E, sphere_channels] 壳层嵌入
            shell_scale: [E, num_heads] 注意力缩放
        """
        # 计算 BCC 特征距离
        d1 = lattice_constant * 0.866  # 第1近邻
        d2 = lattice_constant          # 第2近邻

        # 确定每条边的壳层
        shell_idx = torch.zeros(edge_distance.shape[0], dtype=torch.long,
                                device=edge_distance.device)

        # 使用相对容差
        tolerance = 0.15  # 15% 容差

        mask_1st = (edge_distance - d1).abs() < d1 * tolerance
        mask_2nd = (edge_distance - d2).abs() < d2 * tolerance

        shell_idx[mask_1st] = 1
        shell_idx[mask_2nd] = 2

        # 获取壳层嵌入和缩放
        shell_emb = self.shell_encoder(shell_idx)
        shell_scale = self.shell_scale[shell_idx]

        return shell_idx, shell_emb, shell_scale

    def _extract_lattice_constant(self, data) -> float:
        """从数据中提取晶格常数"""
        if hasattr(data, 'cell') and data.cell is not None:
            cell = data.cell
            if cell.dim() == 3:
                cell = cell[0]  # 取第一个结构的晶胞
            # 假设立方晶系，取第一个维度的长度
            a = cell[0, 0].abs().item()
            return a if a > 0 else 6.94  # 默认值
        return 6.94  # 默认 BCC 晶格常数

    def _compute_symmetry_loss(
        self,
        features: torch.Tensor,
        positions: torch.Tensor,
        batch: torch.Tensor
    ) -> torch.Tensor:
        """
        计算 BCC 对称性约束损失

        检查中心反演对称性：对于每个原子，其特征应该与中心对称位置的特征相似
        """
        batch_size = batch.max().item() + 1
        loss = torch.tensor(0.0, device=features.device)

        for b in range(batch_size):
            mask = batch == b
            if mask.sum() < 2:
                continue

            pos_b = positions[mask]
            feat_b = features[mask]

            # 计算几何中心
            center = pos_b.mean(dim=0)

            # 找每个原子的中心对称位置
            for i in range(len(pos_b)):
                # 计算中心对称位置
                sym_pos = 2 * center - pos_b[i]

                # 找最近的原子
                distances = (pos_b - sym_pos.unsqueeze(0)).norm(dim=-1)
                j = distances.argmin()

                # 特征应该相似
                if i != j:
                    loss = loss + F.mse_loss(feat_b[i], feat_b[j])

        return loss / batch_size

    def forward(self, data):
        """
        前向传播

        Args:
            data: PyG Data 对象，包含：
                - atomic_numbers: [N]
                - pos: [N, 3]
                - batch: [N]
                - edge_index: [2, E] (可选)
                - cell: [B, 3, 3] (可选)

        Returns:
            dict: {'energy': [B], 'forces': [N, 3]}
        """
        atomic_numbers = data.atomic_numbers.long()
        positions = data.pos
        batch = data.batch

        # ========== 构建边 ==========
        if hasattr(data, 'edge_index') and data.edge_index is not None:
            edge_index = data.edge_index
        else:
            edge_index = self._build_edges(positions, batch, data)

        src, dst = edge_index
        edge_vectors = positions[dst] - positions[src]
        edge_distance = edge_vectors.norm(dim=-1)

        # ========== 提取晶格常数 ==========
        lattice_constant = self._extract_lattice_constant(data)

        # ========== 原子嵌入 ==========
        x = self.atom_embedding(atomic_numbers)

        # ========== 锕系元素增强 ==========
        if self.actinide_enhanced:
            # 识别锕系元素（U = 92 及其他）
            is_actinide = (atomic_numbers >= 89) & (atomic_numbers <= 103)
            if is_actinide.any():
                actinide_emb = self.actinide_embedding(atomic_numbers)
                x = torch.cat([x, actinide_emb], dim=-1)
                x = self.f_orbital_projection(x)

        # ========== BCC 方向偏置 ==========
        structure_bias = None
        if self.use_structure_encoding:
            structure_bias = self._compute_structure_bias(edge_vectors)

        # ========== 壳层信息 ==========
        shell_emb = None
        shell_scale = None
        if self.use_shell_aware:
            _, shell_emb, shell_scale = self._compute_shell_info(
                edge_distance, lattice_constant
            )

        # ========== 通过各层 ==========
        symmetry_loss = torch.tensor(0.0, device=x.device)

        for layer in self.layers:
            x = layer(
                x, edge_index, edge_vectors, edge_distance,
                structure_bias=structure_bias,
                shell_emb=shell_emb,
                shell_scale=shell_scale
            )

        # ========== 全局池化 ==========
        batch_size = batch.max().item() + 1
        pooled = torch.zeros(batch_size, x.shape[1], device=x.device)
        pooled.scatter_add_(0, batch.unsqueeze(-1).expand_as(x), x)
        counts = batch.bincount().unsqueeze(-1).clamp(min=1)
        pooled = pooled / counts

        # ========== 能量预测 ==========
        energy = self.energy_head(pooled).squeeze(-1)

        # ========== 原子能量分解 ==========
        if self.energy_decompose:
            atomic_energies = self.atomic_energy_head(x).squeeze(-1)
            baseline = self.element_baseline[atomic_numbers]

            # 锕系元素基线调整
            if self.actinide_enhanced:
                is_actinide = (atomic_numbers >= 89) & (atomic_numbers <= 103)
                if is_actinide.any():
                    baseline = baseline + self.actinide_baseline_shift

            atomic_energies = atomic_energies + baseline

            # 聚合原子能量
            energy_atomic = torch.zeros(batch_size, device=x.device)
            energy_atomic.scatter_add_(0, batch, atomic_energies)
            energy = energy + energy_atomic

            # ========== 力预测 ==========
            forces = None
            if self.regress_forces:
                forces = self.force_head(x)

            # ========== 对称性损失 ==========
            if self.symmetry_constrained and self.training:
                self._symmetry_loss = self._compute_symmetry_loss(x, positions, batch)
            else:
                self._symmetry_loss = torch.tensor(0.0, device=x.device)

            # ========== 与原版一致的返回方式 ==========
            if not self.regress_forces:
                return energy
            else:
                return energy, forces

    def get_symmetry_loss(self) -> torch.Tensor:
        """获取对称性损失（供训练器使用）"""
        return getattr(self, '_symmetry_loss', torch.tensor(0.0))

    def _build_edges(self, positions, batch, data):
        """构建边索引"""
        from torch_geometric.nn import radius_graph

        edge_index = radius_graph(
            positions,
            r=self.max_radius,
            batch=batch,
            max_num_neighbors=self.max_neighbors,
            flow='source_to_target'
        )

        return edge_index


class BCCAwareTransformerLayer(nn.Module):
    """
    BCC 感知的 Transformer 层（边注意力版本）
    """

    def __init__(
            self,
            sphere_channels: int,
            hidden_channels: int,
            num_heads: int,
            use_structure_encoding: bool = True,
            use_shell_aware: bool = True,
    ):
        super().__init__()

        self.sphere_channels = sphere_channels
        self.num_heads = num_heads
        self.use_structure_encoding = use_structure_encoding
        self.use_shell_aware = use_shell_aware
        self.head_dim = sphere_channels // num_heads

        # 消息传递层
        self.norm1 = nn.LayerNorm(sphere_channels)
        self.message_q = nn.Linear(sphere_channels, sphere_channels)
        self.message_k = nn.Linear(sphere_channels, sphere_channels)
        self.message_v = nn.Linear(sphere_channels, sphere_channels)
        self.message_out = nn.Linear(sphere_channels, sphere_channels)

        # FFN
        self.norm2 = nn.LayerNorm(sphere_channels)
        self.ffn = nn.Sequential(
            nn.Linear(sphere_channels, hidden_channels * 2),
            nn.SiLU(),
            nn.Linear(hidden_channels * 2, sphere_channels)
        )

        # 结构偏置投影
        if use_structure_encoding:
            self.bias_proj = nn.Linear(num_heads, num_heads)

    def forward(
            self,
            x: torch.Tensor,
            edge_index: torch.Tensor,
            edge_vectors: torch.Tensor,
            edge_distance: torch.Tensor,
            structure_bias: Optional[torch.Tensor] = None,
            shell_emb: Optional[torch.Tensor] = None,
            shell_scale: Optional[torch.Tensor] = None
    ) -> torch.Tensor:

        # ========== 边注意力（消息传递） ==========
        residual = x
        x = self.norm1(x)

        src, dst = edge_index
        N = x.shape[0]
        E = edge_index.shape[1]

        # 线性投影
        q = self.message_q(x)  # [N, C]
        k = self.message_k(x)  # [N, C]
        v = self.message_v(x)  # [N, C]

        # 重塑为多头
        q = q.view(N, self.num_heads, self.head_dim)  # [N, H, D]
        k = k.view(N, self.num_heads, self.head_dim)  # [N, H, D]
        v = v.view(N, self.num_heads, self.head_dim)  # [N, H, D]

        # 边级别的查询和键
        q_src = q[src]  # [E, H, D]
        k_dst = k[dst]  # [E, H, D]

        # 计算边注意力分数
        attn_scores = (q_src * k_dst).sum(dim=-1) / (self.head_dim ** 0.5)  # [E, H]

        # ========== 应用结构偏置（边级别） ==========
        if self.use_structure_encoding and structure_bias is not None:
            # structure_bias: [E, num_heads]
            attn_scores = attn_scores + structure_bias

        # ========== 应用壳层缩放（边级别） ==========
        if self.use_shell_aware and shell_scale is not None:
            # shell_scale: [E, num_heads]
            attn_scores = attn_scores * shell_scale

        # Softmax 归一化（每个目标节点的所有入边）
        attn_weights = torch_geometric.utils.softmax(attn_scores, dst)  # [E, H]

        # 聚合消息
        v_src = v[src]  # [E, H, D]
        messages = v_src * attn_weights.unsqueeze(-1)  # [E, H, D]

        # 散射聚合到目标节点
        x_new = torch.zeros(N, self.num_heads, self.head_dim, device=x.device)
        x_new.scatter_add_(0, dst.unsqueeze(-1).unsqueeze(-1).expand_as(messages), messages)
        x_new = x_new.view(N, -1)  # [N, C]
        x_new = self.message_out(x_new)

        x = residual + x_new

        # ========== FFN ==========
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = residual + x

        return x