import copy
import math
from typing import List

import torch
import torch.nn as nn
import torch_geometric

from .activation import (
    GateActivation,
    S2Activation,
    SeparableS2Activation,
    SmoothLeakyReLU,
)
from .drop import EquivariantDropoutArraySphericalHarmonics, GraphDropPath
from .layer_norm import get_normalization_layer
from .radial_function import RadialFunction
from .so2_ops import SO2_Convolution
from .so3 import SO3_Embedding, SO3_LinearV2


class SO2EquivariantGraphAttention(torch.nn.Module):
    """
    SO2EquivariantGraphAttention: Perform MLP attention + non-linear message passing
    增强版：支持BCC结构的方向偏置、距离感知和原子对类型编码
    """

    def __init__(
            self,
            sphere_channels: int,
            hidden_channels: int,
            num_heads: int,
            attn_alpha_channels: int,
            attn_value_channels: int,
            output_channels: int,
            lmax_list: List[int],
            mmax_list: List[int],
            SO3_rotation,
            mappingReduced,
            SO3_grid,
            max_num_elements: int,
            edge_channels_list,
            use_atom_edge_embedding: bool = True,
            use_m_share_rad: bool = False,
            activation="scaled_silu",
            use_s2_act_attn: bool = False,
            use_attn_renorm: bool = True,
            use_gate_act: bool = False,
            use_sep_s2_act: bool = True,
            alpha_drop: float = 0.0,
            # BCC特定参数
            use_bcc_direction_bias: bool = False,
            bcc_optimized_radial: bool = False,
            use_bcc_type_attention: bool = False,
            use_multi_scale: bool = False,
    ):
        super(SO2EquivariantGraphAttention, self).__init__()

        self.sphere_channels = sphere_channels
        self.hidden_channels = hidden_channels
        self.num_heads = num_heads
        self.attn_alpha_channels = attn_alpha_channels
        self.attn_value_channels = attn_value_channels
        self.output_channels = output_channels
        self.lmax_list = lmax_list
        self.mmax_list = mmax_list
        self.num_resolutions = len(self.lmax_list)

        self.SO3_rotation = SO3_rotation
        self.mappingReduced = mappingReduced
        self.SO3_grid = SO3_grid

        # BCC特定参数
        self.use_bcc_direction_bias = use_bcc_direction_bias
        self.bcc_optimized_radial = bcc_optimized_radial
        self.use_bcc_type_attention = use_bcc_type_attention
        self.use_multi_scale = use_multi_scale

        # Create edge scalar (invariant to rotations) features
        self.max_num_elements = max_num_elements
        self.edge_channels_list = copy.deepcopy(edge_channels_list)
        self.use_atom_edge_embedding = use_atom_edge_embedding
        self.use_m_share_rad = use_m_share_rad

        if self.use_atom_edge_embedding:
            self.source_embedding = nn.Embedding(
                self.max_num_elements, self.edge_channels_list[-1]
            )
            self.target_embedding = nn.Embedding(
                self.max_num_elements, self.edge_channels_list[-1]
            )
            nn.init.uniform_(self.source_embedding.weight.data, -0.001, 0.001)
            nn.init.uniform_(self.target_embedding.weight.data, -0.001, 0.001)

            # BCC原子对类型编码
            if self.use_bcc_type_attention:
                self.type_pair_encoder = nn.Embedding(
                    self.max_num_elements * self.max_num_elements,
                    2 * self.edge_channels_list[-1]
                )
                nn.init.uniform_(self.type_pair_encoder.weight.data, -0.001, 0.001)

            self.edge_channels_list[0] = (
                    self.edge_channels_list[0] + 2 * self.edge_channels_list[-1]
            )
        else:
            self.source_embedding, self.target_embedding = None, None
            self.type_pair_encoder = None

        # BCC方向偏置
        if self.use_bcc_direction_bias:
            self.register_buffer(
                "bcc_directions",
                self._get_bcc_directions()
            )
            self.direction_encoder = nn.Sequential(
                nn.Linear(3, 32),
                nn.SiLU(),
                nn.Linear(32, num_heads)
            )

        # BCC距离感知径向基
        if self.bcc_optimized_radial:
            self.register_buffer(
                "bcc_distances",
                torch.tensor([2.48, 2.87], dtype=torch.float32)
            )
            self.distance_bias_encoder = nn.Sequential(
                nn.Linear(1, 16),
                nn.SiLU(),
                nn.Linear(16, 2 * sphere_channels)
            )

        self.use_s2_act_attn = use_s2_act_attn
        self.use_attn_renorm = use_attn_renorm
        self.use_gate_act = use_gate_act
        self.use_sep_s2_act = use_sep_s2_act

        assert not self.use_s2_act_attn

        # Create SO(2) convolution blocks
        extra_m0_output_channels = None
        if not self.use_s2_act_attn:
            extra_m0_output_channels = (
                    self.num_heads * self.attn_alpha_channels
            )
            if self.use_gate_act:
                extra_m0_output_channels = (
                        extra_m0_output_channels
                        + max(self.lmax_list) * self.hidden_channels
                )
            else:
                if self.use_sep_s2_act:
                    extra_m0_output_channels = (
                            extra_m0_output_channels + self.hidden_channels
                    )

        # 多尺度卷积
        if self.use_multi_scale:
            self.scales = [2.5, 3.0, 3.8]  # BCC的三个邻居壳层
            self.scale_convs = nn.ModuleList()
            for _ in self.scales:
                if self.use_m_share_rad:
                    conv = SO2_Convolution(
                        2 * self.sphere_channels,
                        self.hidden_channels,
                        self.lmax_list,
                        self.mmax_list,
                        self.mappingReduced,
                        internal_weights=(False if not self.use_m_share_rad else True),
                        edge_channels_list=(self.edge_channels_list if not self.use_m_share_rad else None),
                        extra_m0_output_channels=extra_m0_output_channels,
                    )
                else:
                    conv = SO2_Convolution(
                        2 * self.sphere_channels,
                        self.hidden_channels,
                        self.lmax_list,
                        self.mmax_list,
                        self.mappingReduced,
                        internal_weights=(False if not self.use_m_share_rad else True),
                        edge_channels_list=(self.edge_channels_list if not self.use_m_share_rad else None),
                        extra_m0_output_channels=extra_m0_output_channels,
                    )
                self.scale_convs.append(conv)
            self.fusion_weights = nn.Parameter(torch.ones(len(self.scales)) / len(self.scales))

        if self.use_m_share_rad:
            self.edge_channels_list = self.edge_channels_list + [
                2 * self.sphere_channels * (max(self.lmax_list) + 1)
            ]
            self.rad_func = RadialFunction(self.edge_channels_list)
            expand_index = torch.zeros([(max(self.lmax_list) + 1) ** 2]).long()
            for lval in range(max(self.lmax_list) + 1):
                start_idx = lval ** 2
                length = 2 * lval + 1
                expand_index[start_idx: (start_idx + length)] = lval
            self.register_buffer("expand_index", expand_index)

        if not self.use_multi_scale:
            self.so2_conv_1 = SO2_Convolution(
                2 * self.sphere_channels,
                self.hidden_channels,
                self.lmax_list,
                self.mmax_list,
                self.mappingReduced,
                internal_weights=(False if not self.use_m_share_rad else True),
                edge_channels_list=(
                    self.edge_channels_list if not self.use_m_share_rad else None
                ),
                extra_m0_output_channels=extra_m0_output_channels,
            )

        if self.use_s2_act_attn:
            self.alpha_norm = None
            self.alpha_act = None
            self.alpha_dot = None
        else:
            if self.use_attn_renorm:
                self.alpha_norm = torch.nn.LayerNorm(self.attn_alpha_channels)
            else:
                self.alpha_norm = torch.nn.Identity()
            self.alpha_act = SmoothLeakyReLU()
            self.alpha_dot = torch.nn.Parameter(
                torch.randn(self.num_heads, self.attn_alpha_channels)
            )
            std = 1.0 / math.sqrt(self.attn_alpha_channels)
            torch.nn.init.uniform_(self.alpha_dot, -std, std)

        self.alpha_dropout = None
        if alpha_drop != 0.0:
            self.alpha_dropout = torch.nn.Dropout(alpha_drop)

        if self.use_gate_act:
            self.gate_act = GateActivation(
                lmax=max(self.lmax_list),
                mmax=max(self.mmax_list),
                num_channels=self.hidden_channels,
            )
        else:
            if self.use_sep_s2_act:
                self.s2_act = SeparableS2Activation(
                    lmax=max(self.lmax_list), mmax=max(self.mmax_list)
                )
            else:
                self.s2_act = S2Activation(
                    lmax=max(self.lmax_list), mmax=max(self.mmax_list)
                )

        self.so2_conv_2 = SO2_Convolution(
            self.hidden_channels,
            self.num_heads * self.attn_value_channels,
            self.lmax_list,
            self.mmax_list,
            self.mappingReduced,
            internal_weights=True,
            edge_channels_list=None,
            extra_m0_output_channels=(
                self.num_heads if self.use_s2_act_attn else None
            ),
        )

        self.proj = SO3_LinearV2(
            self.num_heads * self.attn_value_channels,
            self.output_channels,
            lmax=self.lmax_list[0],
        )

    def _get_bcc_directions(self):
        """生成BCC结构的特征方向"""
        directions = []
        # 最近邻方向 (体对角线)
        for dx in [-1, 1]:
            for dy in [-1, 1]:
                for dz in [-1, 1]:
                    norm = (dx ** 2 + dy ** 2 + dz ** 2) ** 0.5
                    directions.append([dx / norm, dy / norm, dz / norm])
        # 次近邻方向 (轴向)
        for axis in range(3):
            for sign in [-1, 1]:
                vec = [0.0, 0.0, 0.0]
                vec[axis] = sign
                directions.append(vec)
        # 去重
        unique_dirs = []
        for d in directions:
            if not any(all(abs(d[i] - u[i]) < 1e-6 for i in range(3)) for u in unique_dirs):
                unique_dirs.append(d)
        return torch.tensor(unique_dirs, dtype=torch.float32)

    def _compute_direction_bias(self, edge_vectors):
        """计算边方向与BCC特征方向的相似度偏置"""
        edge_vectors_norm = edge_vectors / (edge_vectors.norm(dim=-1, keepdim=True) + 1e-8)
        cos_sim = edge_vectors_norm @ self.bcc_directions.T
        max_sim = cos_sim.max(dim=-1)[0]
        bias = self.direction_encoder(max_sim.unsqueeze(-1))
        return bias

    def forward(
            self,
            x: torch.Tensor,
            atomic_numbers,
            edge_distance: torch.Tensor,
            edge_index,
            edge_vectors=None,  # 新增：边的方向向量
    ):

        # Compute edge scalar features (invariant to rotations)
        if self.use_atom_edge_embedding:
            source_element = atomic_numbers[edge_index[0]]
            target_element = atomic_numbers[edge_index[1]]
            source_embedding = self.source_embedding(source_element)
            target_embedding = self.target_embedding(target_element)

            # BCC原子对类型编码
            if self.use_bcc_type_attention:
                type_pair_idx = source_element * self.max_num_elements + target_element
                type_embedding = self.type_pair_encoder(type_pair_idx)
                source_embedding = source_embedding + type_embedding[:, :self.edge_channels_list[-1]]
                target_embedding = target_embedding + type_embedding[:, self.edge_channels_list[-1]:]

            x_edge = torch.cat(
                (edge_distance, source_embedding, target_embedding), dim=1
            )
        else:
            x_edge = edge_distance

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

        # BCC距离感知径向基
        if self.bcc_optimized_radial and edge_vectors is not None:
            dist_diff = torch.abs(edge_distance - self.bcc_distances[0])
            dist_bias = self.distance_bias_encoder(dist_diff.unsqueeze(-1))
            x_message.embedding = x_message.embedding * (1 + dist_bias.unsqueeze(1))

        if self.use_m_share_rad:
            x_edge_weight = self.rad_func(x_edge)
            x_edge_weight = x_edge_weight.reshape(
                -1, (max(self.lmax_list) + 1), 2 * self.sphere_channels
            )
            x_edge_weight = torch.index_select(
                x_edge_weight, dim=1, index=self.expand_index
            )
            x_message.embedding = x_message.embedding * x_edge_weight

        x_message._rotate(self.SO3_rotation, self.lmax_list, self.mmax_list)

        # 多尺度消息传递
        if self.use_multi_scale and edge_vectors is not None:
            # 计算边距离
            edge_distances = edge_distance.squeeze()
            multi_scale_messages = []
            multi_scale_alphas = []

            for scale_idx, scale_conv in enumerate(self.scale_convs):
                scale = self.scales[scale_idx]
                # 选择该尺度的边（±0.5Å范围）
                mask = (edge_distances > scale - 0.5) & (edge_distances < scale + 0.5)
                if mask.sum() > 0:
                    # 创建子消息
                    x_message_scale = SO3_Embedding(
                        0,
                        x_message.lmax_list.copy(),
                        x_message.num_channels,
                        device=x_message.device,
                        dtype=x_message.dtype,
                    )
                    x_message_scale.set_embedding(x_message.embedding[mask])
                    x_message_scale.set_lmax_mmax(self.lmax_list.copy(), self.mmax_list.copy())

                    x_edge_scale = x_edge[mask]

                    if self.use_s2_act_attn:
                        x_message_scale = scale_conv(x_message_scale, x_edge_scale)
                    else:
                        x_message_scale, x_0_extra = scale_conv(x_message_scale, x_edge_scale)
                        multi_scale_alphas.append(x_0_extra)

                    multi_scale_messages.append(x_message_scale)

            if multi_scale_messages:
                # 融合多尺度消息
                weights = torch.softmax(self.fusion_weights, dim=0)
                x_message = multi_scale_messages[0]
                for idx, msg in enumerate(multi_scale_messages[1:]):
                    for l in range(len(x_message.embedding)):
                        x_message.embedding[l] = x_message.embedding[l] + weights[idx + 1] * msg.embedding[l]

                if multi_scale_alphas:
                    x_0_extra = torch.cat(multi_scale_alphas, dim=0)
                else:
                    x_0_extra = None
            else:
                if self.use_s2_act_attn:
                    x_message = self.so2_conv_1(x_message, x_edge)
                else:
                    x_message, x_0_extra = self.so2_conv_1(x_message, x_edge)
        else:
            if self.use_s2_act_attn:
                x_message = self.so2_conv_1(x_message, x_edge)
            else:
                x_message, x_0_extra = self.so2_conv_1(x_message, x_edge)

        if self.use_s2_act_attn:
            pass
        else:
            x_alpha_num_channels = self.num_heads * self.attn_alpha_channels
            if self.use_gate_act:
                x_0_gating = x_0_extra.narrow(
                    1,
                    x_alpha_num_channels,
                    x_0_extra.shape[1] - x_alpha_num_channels,
                )
                x_0_alpha = x_0_extra.narrow(
                    1, 0, x_alpha_num_channels
                )
                x_message.embedding = self.gate_act(
                    x_0_gating, x_message.embedding
                )
            else:
                if self.use_sep_s2_act:
                    x_0_gating = x_0_extra.narrow(
                        1,
                        x_alpha_num_channels,
                        x_0_extra.shape[1] - x_alpha_num_channels,
                    )
                    x_0_alpha = x_0_extra.narrow(
                        1, 0, x_alpha_num_channels
                    )
                    x_message.embedding = self.s2_act(
                        x_0_gating, x_message.embedding, self.SO3_grid
                    )
                else:
                    x_0_alpha = x_0_extra
                    x_message.embedding = self.s2_act(
                        x_message.embedding, self.SO3_grid
                    )

        if self.use_s2_act_attn:
            x_message, x_0_extra = self.so2_conv_2(x_message, x_edge)
        else:
            x_message = self.so2_conv_2(x_message, x_edge)

        if self.use_s2_act_attn:
            alpha = x_0_extra
        else:
            x_0_alpha = x_0_alpha.reshape(
                -1, self.num_heads, self.attn_alpha_channels
            )
            x_0_alpha = self.alpha_norm(x_0_alpha)
            x_0_alpha = self.alpha_act(x_0_alpha)
            alpha = torch.einsum("bik, ik -> bi", x_0_alpha, self.alpha_dot)

        # BCC方向偏置
        if self.use_bcc_direction_bias and edge_vectors is not None:
            direction_bias = self._compute_direction_bias(edge_vectors)
            alpha = alpha + direction_bias.squeeze(-1)

        alpha = torch_geometric.utils.softmax(alpha, edge_index[1])
        alpha = alpha.reshape(alpha.shape[0], 1, self.num_heads, 1)
        if self.alpha_dropout is not None:
            alpha = self.alpha_dropout(alpha)

        attn = x_message.embedding
        attn = attn.reshape(
            attn.shape[0],
            attn.shape[1],
            self.num_heads,
            self.attn_value_channels,
        )
        attn = attn * alpha
        attn = attn.reshape(
            attn.shape[0],
            attn.shape[1],
            self.num_heads * self.attn_value_channels,
        )
        x_message.embedding = attn

        x_message._rotate_inv(self.SO3_rotation, self.mappingReduced)

        x_message._reduce_edge(edge_index[1], len(x.embedding))

        out_embedding = self.proj(x_message)

        return out_embedding


class FeedForwardNetwork(torch.nn.Module):
    """FeedForwardNetwork - 保持不变"""
    # ... (保持原有代码不变)
    pass


class TransBlockV2(torch.nn.Module):
    """
    TransBlockV2: Transformer block for EquiformerV2
    增强版：支持BCC对称性损失
    """

    def __init__(
            self,
            sphere_channels: int,
            attn_hidden_channels: int,
            num_heads: int,
            attn_alpha_channels: int,
            attn_value_channels: int,
            ffn_hidden_channels: int,
            output_channels: int,
            lmax_list: List[int],
            mmax_list: List[int],
            SO3_rotation,
            mappingReduced,
            SO3_grid,
            max_num_elements: int,
            edge_channels_list: List[int],
            use_atom_edge_embedding: bool = True,
            use_m_share_rad: bool = False,
            attn_activation: str = "silu",
            use_s2_act_attn: bool = False,
            use_attn_renorm: bool = True,
            ffn_activation: str = "silu",
            use_gate_act: bool = False,
            use_grid_mlp: bool = False,
            use_sep_s2_act: bool = True,
            norm_type: str = "rms_norm_sh",
            alpha_drop: float = 0.0,
            drop_path_rate: float = 0.0,
            proj_drop: float = 0.0,
            # BCC特定参数
            use_bcc_direction_bias: bool = False,
            bcc_optimized_radial: bool = False,
            use_bcc_type_attention: bool = False,
            use_multi_scale: bool = False,
            use_bcc_symmetry_loss: bool = False,
    ) -> None:
        super(TransBlockV2, self).__init__()

        max_lmax = max(lmax_list)
        self.norm_1 = get_normalization_layer(
            norm_type, lmax=max_lmax, num_channels=sphere_channels
        )

        self.ga = SO2EquivariantGraphAttention(
            sphere_channels=sphere_channels,
            hidden_channels=attn_hidden_channels,
            num_heads=num_heads,
            attn_alpha_channels=attn_alpha_channels,
            attn_value_channels=attn_value_channels,
            output_channels=sphere_channels,
            lmax_list=lmax_list,
            mmax_list=mmax_list,
            SO3_rotation=SO3_rotation,
            mappingReduced=mappingReduced,
            SO3_grid=SO3_grid,
            max_num_elements=max_num_elements,
            edge_channels_list=edge_channels_list,
            use_atom_edge_embedding=use_atom_edge_embedding,
            use_m_share_rad=use_m_share_rad,
            activation=attn_activation,
            use_s2_act_attn=use_s2_act_attn,
            use_attn_renorm=use_attn_renorm,
            use_gate_act=use_gate_act,
            use_sep_s2_act=use_sep_s2_act,
            alpha_drop=alpha_drop,
            use_bcc_direction_bias=use_bcc_direction_bias,
            bcc_optimized_radial=bcc_optimized_radial,
            use_bcc_type_attention=use_bcc_type_attention,
            use_multi_scale=use_multi_scale,
        )

        self.drop_path = (
            GraphDropPath(drop_path_rate) if drop_path_rate > 0.0 else None
        )
        self.proj_drop = (
            EquivariantDropoutArraySphericalHarmonics(
                proj_drop, drop_graph=False
            )
            if proj_drop > 0.0
            else None
        )

        self.norm_2 = get_normalization_layer(
            norm_type, lmax=max_lmax, num_channels=sphere_channels
        )

        self.ffn = FeedForwardNetwork(
            sphere_channels=sphere_channels,
            hidden_channels=ffn_hidden_channels,
            output_channels=output_channels,
            lmax_list=lmax_list,
            mmax_list=mmax_list,
            SO3_grid=SO3_grid,
            activation=ffn_activation,
            use_gate_act=use_gate_act,
            use_grid_mlp=use_grid_mlp,
            use_sep_s2_act=use_sep_s2_act,
        )

        # BCC对称性损失
        self.use_bcc_symmetry_loss = use_bcc_symmetry_loss
        if self.use_bcc_symmetry_loss:
            self.symmetry_loss_weight = 0.01
            self.symmetry_loss = None

        if sphere_channels != output_channels:
            self.ffn_shortcut = SO3_LinearV2(
                sphere_channels, output_channels, lmax=max_lmax
            )
        else:
            self.ffn_shortcut = None

    def _get_bcc_symmetry_ops(self, atomic_numbers, pos):
        """生成BCC晶体对称操作的原子置换索引（简化版）"""
        # 这是一个简化的实现，实际需要根据具体结构计算
        # 对于16原子BCC，返回单位操作
        return torch.arange(len(atomic_numbers), device=atomic_numbers.device)

    def compute_symmetry_loss(self, x_embedding, atomic_numbers, pos):
        """计算对称性一致性损失"""
        if not self.use_bcc_symmetry_loss:
            return 0.0

        # 获取对称操作
        perm = self._get_bcc_symmetry_ops(atomic_numbers, pos)
        if perm is None:
            return 0.0

        # 对称操作后的特征
        x_sym = x_embedding[perm]
        # 计算特征差异
        loss = torch.mean((x_sym - x_embedding) ** 2)
        return self.symmetry_loss_weight * loss

    def forward(
            self,
            x,
            atomic_numbers,
            edge_distance,
            edge_index,
            batch,
            pos=None,
            edge_vectors=None,
    ):

        # 计算对称性损失
        if self.use_bcc_symmetry_loss and pos is not None:
            self.symmetry_loss = self.compute_symmetry_loss(
                x.embedding, atomic_numbers, pos
            )
        else:
            self.symmetry_loss = None

        output_embedding = x

        x_res = output_embedding.embedding
        output_embedding.embedding = self.norm_1(output_embedding.embedding)
        output_embedding = self.ga(
            output_embedding, atomic_numbers, edge_distance, edge_index, edge_vectors
        )

        if self.drop_path is not None:
            output_embedding.embedding = self.drop_path(
                output_embedding.embedding, batch
            )
        if self.proj_drop is not None:
            output_embedding.embedding = self.proj_drop(
                output_embedding.embedding, batch
            )

        output_embedding.embedding = output_embedding.embedding + x_res

        x_res = output_embedding.embedding
        output_embedding.embedding = self.norm_2(output_embedding.embedding)
        output_embedding = self.ffn(output_embedding)

        if self.drop_path is not None:
            output_embedding.embedding = self.drop_path(
                output_embedding.embedding, batch
            )
        if self.proj_drop is not None:
            output_embedding.embedding = self.proj_drop(
                output_embedding.embedding, batch
            )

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

        return output_embedding