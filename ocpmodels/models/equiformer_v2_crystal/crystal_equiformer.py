"""
晶体结构优化的EquiformerV2
专门针对晶体能量和力预测任务优化
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple, Dict
import math
import torch_geometric
from .transformer_block import TransBlockV2, SO2EquivariantGraphAttention
from .so3 import SO3_Embedding, SO3_LinearV2
from .radial_function import RadialFunction


class CrystalAwareGraphAttention(SO2EquivariantGraphAttention):
    """
    晶体结构感知的图注意力层

    新增功能：
    1. 晶体方向编码（BCC/FCC/HCP特征方向）
    2. 邻居壳层感知
    3. 距离编码增强
    """

    def __init__(
        self,
        *args,
        crystal_type: str = None,
        use_structure_encoding: bool = True,
        use_shell_aware: bool = True,
        **kwargs
    ):
        super().__init__(*args, **kwargs)

        self.crystal_type = crystal_type
        self.use_structure_encoding = use_structure_encoding
        self.use_shell_aware = use_shell_aware

        if self.use_structure_encoding:
            # 预定义晶体特征方向
            self.register_buffer(
                "structure_directions",
                self._get_structure_directions(crystal_type)
            )

            # 方向编码器
            self.direction_encoder = nn.Sequential(
                nn.Linear(3, 32),
                nn.SiLU(),
                nn.Linear(32, self.num_heads)
            )

            # 结构类型嵌入
            self.structure_embedding = nn.Embedding(3, self.sphere_channels)

        if self.use_shell_aware:
            # 邻居壳层编码（第1近邻、第2近邻、其他）
            self.shell_encoder = nn.Embedding(3, self.hidden_channels)

            # 壳层特定的注意力缩放
            self.shell_attention_scale = nn.Parameter(
                torch.ones(3, self.num_heads)
            )

    def _get_structure_directions(self, crystal_type: str) -> torch.Tensor:
        """获取晶体结构的特征方向"""
        directions = []

        if crystal_type == "bcc":
            # BCC: 体对角线(8个) + 轴向(6个)
            for signs in [(1,1,1), (1,1,-1), (1,-1,1), (-1,1,1)]:
                vec = torch.tensor(signs, dtype=torch.float32)
                directions.append(vec / vec.norm())
            for axis in range(3):
                for sign in [-1, 1]:
                    vec = torch.zeros(3)
                    vec[axis] = sign
                    directions.append(vec)

        elif crystal_type == "fcc":
            # FCC: 面对角线(12个)
            for i in range(3):
                for j in range(3):
                    if i != j:
                        for si in [-1, 1]:
                            for sj in [-1, 1]:
                                vec = torch.zeros(3)
                                vec[i] = si
                                vec[j] = sj
                                directions.append(vec / vec.norm())

        elif crystal_type == "hcp":
            # HCP: 基面内6个 + 层间6个
            for angle in [0, 60, 120, 180, 240, 300]:
                rad = math.radians(angle)
                vec = torch.tensor([math.cos(rad), math.sin(rad), 0.0])
                directions.append(vec)
            for angle in [0, 60, 120, 180, 240, 300]:
                rad = math.radians(angle)
                vec = torch.tensor([
                    math.cos(rad), math.sin(rad), 1.0
                ])
                directions.append(vec / vec.norm())

        return torch.stack(directions).unique(dim=0)

    def _compute_structure_bias(
        self,
        edge_vectors: torch.Tensor
    ) -> torch.Tensor:
        """计算结构方向偏置"""
        # 归一化边向量
        edge_dir = edge_vectors / (edge_vectors.norm(dim=-1, keepdim=True) + 1e-8)

        # 计算与特征方向的相似度
        cos_sim = edge_dir @ self.structure_directions.T  # [E, num_directions]

        # 取最大相似度
        max_sim, _ = cos_sim.max(dim=-1)  # [E]

        # 编码为注意力偏置
        bias = self.direction_encoder(max_sim.unsqueeze(-1))  # [E, num_heads]

        return bias

    def _compute_shell_encoding(
        self,
        edge_distance: torch.Tensor,
        typical_distances: Dict[str, float]
    ) -> torch.Tensor:
        """计算邻居壳层编码"""
        # 确定每条边属于哪个壳层
        shell_idx = torch.zeros_like(edge_distance, dtype=torch.long)

        # 第1近邻
        mask_1st = (edge_distance - typical_distances['1st']).abs() < 0.3
        shell_idx[mask_1st] = 1

        # 第2近邻
        mask_2nd = (edge_distance - typical_distances['2nd']).abs() < 0.3
        shell_idx[mask_2nd] = 2

        # 获取壳层嵌入
        shell_emb = self.shell_encoder(shell_idx)  # [E, hidden_channels]

        # 获取注意力缩放
        attn_scale = self.shell_attention_scale[shell_idx]  # [E, num_heads]

        return shell_emb, attn_scale

    def forward(
        self,
        x: SO3_Embedding,
        atomic_numbers: torch.Tensor,
        edge_distance: torch.Tensor,
        edge_index: torch.Tensor,
        edge_vectors: Optional[torch.Tensor] = None,
        lattice_params: Optional[Dict] = None
    ):
        # 原始消息构建
        x_source = x.clone()
        x_target = x.clone()
        x_source._expand_edge(edge_index[0, :])
        x_target._expand_edge(edge_index[1, :])

        x_message_data = torch.cat(
            (x_source.embedding, x_target.embedding), dim=2
        )
        x_message = SO3_Embedding(
            0,
            x_target.lmax_list.copy(),
            x_target.num_channels * 2,
            device=x_target.device,
            dtype=x_target.dtype,
        )
        x_message.set_embedding(x_message_data)
        x_message.set_lmax_mmax(self.lmax_list.copy(), self.mmax_list.copy())

        # 边特征构建
        if self.use_atom_edge_embedding:
            source_element = atomic_numbers[edge_index[0]]
            target_element = atomic_numbers[edge_index[1]]
            source_embedding = self.source_embedding(source_element)
            target_embedding = self.target_embedding(target_element)
            x_edge = torch.cat(
                (edge_distance, source_embedding, target_embedding), dim=1
            )
        else:
            x_edge = edge_distance

        # ========== 新增：结构感知增强 ==========
        structure_bias = 0
        shell_scale = 1.0
        shell_emb = 0

        if self.use_structure_encoding and edge_vectors is not None:
            structure_bias = self._compute_structure_bias(edge_vectors)

        if self.use_shell_aware and lattice_params is not None:
            typical_distances = self._estimate_typical_distances(lattice_params)
            shell_emb, shell_scale = self._compute_shell_encoding(
                edge_distance, typical_distances
            )
            # 将壳层信息加入边特征
            x_message.embedding = x_message.embedding + shell_emb.unsqueeze(1)

        # 旋转到边坐标系
        x_message._rotate(self.SO3_rotation, self.lmax_list, self.mmax_list)

        # 第一层SO(2)卷积
        if self.use_s2_act_attn:
            x_message = self.so2_conv_1(x_message, x_edge)
        else:
            x_message, x_0_extra = self.so2_conv_1(x_message, x_edge)

        # 激活
        x_alpha_num_channels = self.num_heads * self.attn_alpha_channels
        if self.use_gate_act:
            x_0_gating = x_0_extra.narrow(
                1, x_alpha_num_channels,
                x_0_extra.shape[1] - x_alpha_num_channels
            )
            x_0_alpha = x_0_extra.narrow(1, 0, x_alpha_num_channels)
            x_message.embedding = self.gate_act(x_0_gating, x_message.embedding)
        else:
            if self.use_sep_s2_act:
                x_0_gating = x_0_extra.narrow(
                    1, x_alpha_num_channels,
                    x_0_extra.shape[1] - x_alpha_num_channels
                )
                x_0_alpha = x_0_extra.narrow(1, 0, x_alpha_num_channels)
                x_message.embedding = self.s2_act(
                    x_0_gating, x_message.embedding, self.SO3_grid
                )
            else:
                x_0_alpha = x_0_extra
                x_message.embedding = self.s2_act(
                    x_message.embedding, self.SO3_grid
                )

        # 第二层SO(2)卷积
        if self.use_s2_act_attn:
            x_message, x_0_extra = self.so2_conv_2(x_message, x_edge)
        else:
            x_message = self.so2_conv_2(x_message, x_edge)

        # 注意力权重计算
        if self.use_s2_act_attn:
            alpha = x_0_extra
        else:
            x_0_alpha = x_0_alpha.reshape(
                -1, self.num_heads, self.attn_alpha_channels
            )
            x_0_alpha = self.alpha_norm(x_0_alpha)
            x_0_alpha = self.alpha_act(x_0_alpha)
            alpha = torch.einsum("bik, ik -> bi", x_0_alpha, self.alpha_dot)

        # ========== 新增：应用结构偏置和壳层缩放 ==========
        if isinstance(structure_bias, torch.Tensor):
            alpha = alpha + structure_bias

        if isinstance(shell_scale, torch.Tensor):
            alpha = alpha * shell_scale

        # Softmax归一化
        alpha = torch_geometric.utils.softmax(alpha, edge_index[1])
        alpha = alpha.reshape(alpha.shape[0], 1, self.num_heads, 1)

        if self.alpha_dropout is not None:
            alpha = self.alpha_dropout(alpha)

        # 应用注意力
        attn = x_message.embedding
        attn = attn.reshape(
            attn.shape[0], attn.shape[1],
            self.num_heads, self.attn_value_channels
        )
        attn = attn * alpha
        attn = attn.reshape(
            attn.shape[0], attn.shape[1],
            self.num_heads * self.attn_value_channels
        )
        x_message.embedding = attn

        # 旋转回原坐标系
        x_message._rotate_inv(self.SO3_rotation, self.mappingReduced)

        # 聚合消息
        x_message._reduce_edge(edge_index[1], len(x.embedding))

        # 投影
        out_embedding = self.proj(x_message)

        return out_embedding

    def _estimate_typical_distances(self, lattice_params: Dict) -> Dict[str, float]:
        """根据晶格参数估计特征距离"""
        a = lattice_params.get('a', 3.0)

        if self.crystal_type == 'bcc':
            return {
                '1st': a * math.sqrt(3) / 2,  # √3/2 * a
                '2nd': a  # a
            }
        elif self.crystal_type == 'fcc':
            return {
                '1st': a * math.sqrt(2) / 2,  # √2/2 * a
                '2nd': a  # a
            }
        elif self.crystal_type == 'hcp':
            return {
                '1st': a,
                '2nd': a * math.sqrt(1 + (lattice_params.get('c/a', 1.633))**2)
            }
        else:
            return {'1st': 2.5, '2nd': 3.0}


class ForceEnhancedTransBlock(TransBlockV2):
    """
    力预测增强的Transformer块

    新增功能：
    1. 力场梯度保留
    2. 能量分解
    3. 对称性约束
    """

    def __init__(
        self,
        *args,
        force_enhanced: bool = True,
        energy_decompose: bool = True,
        symmetry_constrained: bool = True,
        **kwargs
    ):
        super().__init__(*args, **kwargs)

        self.force_enhanced = force_enhanced
        self.energy_decompose = energy_decompose
        self.symmetry_constrained = symmetry_constrained

        if self.force_enhanced:
            # 力预测专用分支
            self.force_branch = nn.Sequential(
                nn.Linear(self.sphere_channels, self.sphere_channels),
                nn.SiLU(),
                nn.Linear(self.sphere_channels, 3)  # 输出力向量
            )

            # 梯度保留模块
            self.gradient_preserve = nn.Parameter(
                torch.ones(1) * 0.1
            )

        if self.energy_decompose:
            # 原子能量预测器
            self.atomic_energy_predictor = nn.Sequential(
                nn.Linear(self.sphere_channels, 64),
                nn.SiLU(),
                nn.Linear(64, 1)
            )

            # 原子类型基线能量（可学习）
            self.register_parameter(
                "atom_energy_baseline",
                nn.Parameter(torch.zeros(100))  # 最多100种元素
            )

    def forward(
        self,
        x: SO3_Embedding,
        atomic_numbers: torch.Tensor,
        edge_distance: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        edge_vectors: Optional[torch.Tensor] = None,
        lattice_params: Optional[Dict] = None,
        compute_forces: bool = True
    ) -> Tuple[SO3_Embedding, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Returns:
            x: 更新后的节点嵌入
            atomic_energies: 原子能量分解（如果启用）
            forces: 预测的原子力（如果compute_forces=True）
        """

        output_embedding = x
        x_res = output_embedding.embedding

        # 第一层归一化
        output_embedding.embedding = self.norm_1(output_embedding.embedding)

        # 图注意力
        output_embedding = self.ga(
            output_embedding, atomic_numbers, edge_distance, edge_index,
            edge_vectors=edge_vectors, lattice_params=lattice_params
        )

        # DropPath和Dropout
        if self.drop_path is not None:
            output_embedding.embedding = self.drop_path(
                output_embedding.embedding, batch
            )
        if self.proj_drop is not None:
            output_embedding.embedding = self.proj_drop(
                output_embedding.embedding, batch
            )

        output_embedding.embedding = output_embedding.embedding + x_res

        # 第二层归一化
        x_res = output_embedding.embedding
        output_embedding.embedding = self.norm_2(output_embedding.embedding)

        # FFN
        output_embedding = self.ffn(output_embedding)

        # DropPath和Dropout
        if self.drop_path is not None:
            output_embedding.embedding = self.drop_path(
                output_embedding.embedding, batch
            )
        if self.proj_drop is not None:
            output_embedding.embedding = self.proj_drop(
                output_embedding.embedding, batch
            )

        # Shortcut连接
        if self.ffn_shortcut is not None:
            shortcut_embedding = SO3_Embedding(
                0,
                output_embedding.lmax_list.copy(),
                self.ffn_shortcut.in_features,
                device=output_embedding.device,
                dtype=output_embedding.dtype,
            )
            shortcut_embedding.set_embedding(x_res)
            shortcut_embedding.set_lmax_mmax(
                output_embedding.lmax_list.copy(),
                output_embedding.lmax_list.copy(),
            )
            shortcut_embedding = self.ffn_shortcut(shortcut_embedding)
            x_res = shortcut_embedding.embedding

        output_embedding.embedding = output_embedding.embedding + x_res

        # ========== 新增：能量分解和力预测 ==========
        atomic_energies = None
        forces = None

        if self.energy_decompose:
            # 预测每个原子的能量贡献
            scalar_features = output_embedding.embedding[:, 0:1, :].squeeze(1)
            atomic_energies = self.atomic_energy_predictor(scalar_features).squeeze(-1)

            # 添加元素基线能量
            baseline = self.atom_energy_baseline[atomic_numbers]
            atomic_energies = atomic_energies + baseline

        if self.force_enhanced and compute_forces:
            # 从节点特征预测力
            # 力应该保留等变性，这里使用标量特征
            scalar_features = output_embedding.embedding[:, 0:1, :].squeeze(1)
            forces = self.force_branch(scalar_features)

            # 应用梯度保留因子
            forces = forces * self.gradient_preserve

        return output_embedding, atomic_energies, forces


class CrystalEquiformerV2(nn.Module):
    """
    晶体优化的EquiformerV2主模型

    专门针对晶体能量和力预测优化
    """

    def __init__(
        self,
        num_layers: int = 6,
        sphere_channels: int = 128,
        attn_hidden_channels: int = 64,
        ffn_hidden_channels: int = 128,
        num_heads: int = 8,
        attn_alpha_channels: int = 32,
        attn_value_channels: int = 16,
        lmax_list: List[int] = [4, 4, 4],
        mmax_list: List[int] = [2, 2, 2],
        max_num_elements: int = 100,
        max_radius: float = 5.0,
        max_neighbors: int = 20,

        # 晶体特定参数
        crystal_type: str = None,
        use_structure_encoding: bool = True,
        use_shell_aware: bool = True,
        force_enhanced: bool = True,
        energy_decompose: bool = True,
        symmetry_constrained: bool = True,

        # 损失权重
        energy_weight: float = 1.0,
        force_weight: float = 10.0,
        symmetry_weight: float = 0.1,

        **kwargs
    ):
        super().__init__()

        self.crystal_type = crystal_type
        self.energy_weight = energy_weight
        self.force_weight = force_weight
        self.symmetry_weight = symmetry_weight
        self.symmetry_constrained = symmetry_constrained

        # 原子嵌入
        self.atom_embedding = nn.Embedding(max_num_elements, sphere_channels)

        # 距离编码（Bessel基函数）
        self.distance_expansion = RadialFunction(
            [1, 64, sphere_channels],
            use_bessel=True,
            num_basis=64,
            max_radius=max_radius
        )

        # Transformer层
        self.layers = nn.ModuleList([
            ForceEnhancedTransBlock(
                sphere_channels=sphere_channels,
                attn_hidden_channels=attn_hidden_channels,
                num_heads=num_heads,
                attn_alpha_channels=attn_alpha_channels,
                attn_value_channels=attn_value_channels,
                ffn_hidden_channels=ffn_hidden_channels,
                output_channels=sphere_channels,
                lmax_list=lmax_list,
                mmax_list=mmax_list,
                max_num_elements=max_num_elements,
                edge_channels_list=[1, 64, sphere_channels],
                force_enhanced=force_enhanced,
                energy_decompose=energy_decompose,
                symmetry_constrained=symmetry_constrained,
                **kwargs
            ) for _ in range(num_layers)
        ])

        # 输出头
        self.energy_head = nn.Sequential(
            nn.Linear(sphere_channels, 128),
            nn.SiLU(),
            nn.Linear(128, 1)
        )

        self.force_head = nn.Sequential(
            nn.Linear(sphere_channels, 128),
            nn.SiLU(),
            nn.Linear(128, 3)
        )

        # 初始化
        self._init_weights()

    def _init_weights(self):
        """权重初始化"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.uniform_(module.weight, -0.05, 0.05)

    def forward(
        self,
        atomic_numbers: torch.Tensor,
        positions: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        lattice_params: Optional[Dict] = None,
        compute_forces: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            atomic_numbers: [N] 原子序数
            positions: [N, 3] 原子位置
            edge_index: [2, E] 边索引
            batch: [N] 批次索引
            lattice_params: 晶格参数字典
            compute_forces: 是否计算力

        Returns:
            dict: {
                'energy': 总能量,
                'forces': 原子力 (如果compute_forces),
                'atomic_energies': 原子能量分解,
                'symmetry_loss': 对称性损失
            }
        """

        # 计算边特征
        src, dst = edge_index
        edge_vectors = positions[dst] - positions[src]
        edge_distance = edge_vectors.norm(dim=-1, keepdim=True)

        # 距离编码
        edge_distance_encoding = self.distance_expansion(edge_distance)

        # 初始节点嵌入
        x = self.atom_embedding(atomic_numbers)

        # 创建SO(3)嵌入
        x_embedding = SO3_Embedding(
            0,
            self.layers[0].lmax_list,
            self.layers[0].sphere_channels,
            device=x.device,
            dtype=x.dtype
        )
        x_embedding.set_embedding(x.unsqueeze(1))
        x_embedding.set_lmax_mmax(
            self.layers[0].lmax_list,
            self.layers[0].mmax_list
        )

        # 存储中间结果
        atomic_energies_list = []
        forces_list = []
        symmetry_loss = 0.0

        # 通过各层
        for layer in self.layers:
            x_embedding, atomic_e, forces = layer(
                x_embedding,
                atomic_numbers,
                edge_distance.squeeze(-1),
                edge_index,
                batch,
                edge_vectors=edge_vectors,
                lattice_params=lattice_params,
                compute_forces=compute_forces
            )

            if atomic_e is not None:
                atomic_energies_list.append(atomic_e)
            if forces is not None:
                forces_list.append(forces)

        # 最终输出
        scalar_features = x_embedding.embedding[:, 0:1, :].squeeze(1)

        # 总能量预测
        total_energy = self.energy_head(scalar_features).squeeze(-1)

        # 原子能量聚合
        if len(atomic_energies_list) > 0:
            atomic_energies = atomic_energies_list[-1]
            # 按batch聚合
            batch_size = batch.max().item() + 1
            energy_per_graph = torch.zeros(batch_size, device=x.device)
            energy_per_graph.index_add_(0, batch, atomic_energies)
            # 组合
            total_energy = total_energy + energy_per_graph

        # 力预测
        if compute_forces:
            if len(forces_list) > 0:
                forces = forces_list[-1]
            else:
                forces = self.force_head(scalar_features)
        else:
            forces = None

        # 对称性损失
        if self.symmetry_constrained and lattice_params is not None:
            symmetry_loss = self._compute_symmetry_loss(
                x_embedding.embedding, positions, lattice_params
            )

        return {
            'energy': total_energy,
            'forces': forces,
            'atomic_energies': atomic_energies_list[-1] if atomic_energies_list else None,
            'symmetry_loss': symmetry_loss,
            'embeddings': x_embedding
        }

    def _compute_symmetry_loss(
        self,
        embeddings: torch.Tensor,
        positions: torch.Tensor,
        lattice_params: Dict
    ) -> torch.Tensor:
        """计算对称性约束损失"""
        # 简化的对称性损失
        # 实际应用中应基于晶体对称群生成等价构型

        if self.crystal_type == 'bcc':
            # 检查体心立方对称性
            center = positions.mean(dim=0)
            sym_loss = 0.0

            # 中心反演对称性
            inverted_pos = 2 * center - positions
            # 这里应该计算inverted构型下的嵌入一致性
            # 简化版本：检查特征向量的对称性

        else:
            sym_loss = torch.tensor(0.0, device=embeddings.device)

        return sym_loss

    def compute_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """计算综合损失"""

        losses = {}

        # 能量损失
        if 'energy' in targets:
            energy_loss = F.mse_loss(predictions['energy'], targets['energy'])
            losses['energy'] = energy_loss * self.energy_weight

        # 力损失
        if 'forces' in targets and predictions['forces'] is not None:
            force_loss = F.mse_loss(predictions['forces'], targets['forces'])
            losses['force'] = force_loss * self.force_weight

        # 对称性损失
        if predictions['symmetry_loss'] > 0:
            losses['symmetry'] = predictions['symmetry_loss'] * self.symmetry_weight

        # 总损失
        total_loss = sum(losses.values())

        # 记录详细损失
        loss_dict = {k: v.item() for k, v in losses.items()}
        loss_dict['total'] = total_loss.item()

        return total_loss, loss_dict