import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Union

from .structure_learner import RecursiveStructureLearner
from .dynamic_octree_builder import TopDownDynamicOctreeBuilder


class SparseInteractionBlock(nn.Module):
    def __init__(self, channels, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = channels // 2

        self.net = nn.Sequential(
            nn.Linear(channels, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, channels),
            nn.LayerNorm(channels)
        )

    def forward(self, x):
        return self.net(x) + x


class ParamsGenerator(nn.Module):
    def __init__(self, in_dim, reduction_ratio=4):
        super().__init__()
        hidden_dim = max(in_dim // reduction_ratio, 16)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, in_dim * 4)
        )

        last_linear = self.mlp[-1]

        nn.init.xavier_uniform_(last_linear.weight, gain=0.5)

        with torch.no_grad():
            last_linear.bias.fill_(0.0)

            last_linear.bias[0:in_dim].fill_(1.0)
            last_linear.bias[in_dim:2*in_dim].fill_(1.0)
            last_linear.bias[2*in_dim:3*in_dim].fill_(0)
            last_linear.bias[3*in_dim:].fill_(1.0)

    def forward(self, x):
        params = self.mlp(x)
        a, b, c, d = torch.chunk(params, 4, dim=-1)

        a = F.silu(a)
        b = F.silu(b)

        return a, b, c, d


class GatedTreeGrootBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.leaf_gate_up = ParamsGenerator(dim)
        self.parent_gate_up = ParamsGenerator(dim)

        self.parent_gate_down = ParamsGenerator(dim)
        self.grandparent_gate_down = ParamsGenerator(dim)
        self.leaf_gate_down = ParamsGenerator(dim)

        self.parent_norm = nn.LayerNorm(dim)
        self.grandparent_norm = nn.LayerNorm(dim)

        self.output_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim)
        )

    def forward(self, x_leaf, octree_info):
        device = x_leaf.device
        dtype = x_leaf.dtype

        C = x_leaf.shape[1]

        parent_indices = octree_info['parent_indices']
        grandparent_indices = octree_info['grandparent_indices']
        num_parents = octree_info['num_parents']
        num_grandparents = octree_info['num_grandparents']

        with torch.cuda.amp.autocast(enabled=False):
            x_leaf_f32 = x_leaf.float()

            A_leaf_up, _, _, _ = self.leaf_gate_up(x_leaf_f32)

            message_to_parent = x_leaf_f32 * A_leaf_up

            feat_parent = torch.zeros((num_parents, C), device=device, dtype=torch.float32)
            idx_p_expanded = parent_indices.unsqueeze(1).expand(-1, C)
            feat_parent.scatter_add_(0, idx_p_expanded, message_to_parent)

            feat_parent = self.parent_norm(feat_parent)

            A_parent_up, _, _, _ = self.parent_gate_up(feat_parent)

            message_to_gp = feat_parent * A_parent_up

            feat_gp = torch.zeros((num_grandparents, C), device=device, dtype=torch.float32)
            idx_gp_expanded = grandparent_indices.unsqueeze(1).expand(-1, C)
            feat_gp.scatter_add_(0, idx_gp_expanded, message_to_gp)

            feat_gp = self.grandparent_norm(feat_gp)

            _, B_gp, _, _ = self.grandparent_gate_down(feat_gp)

            feat_gp = feat_gp * B_gp

            A_parent_down, B_p_down, _, _ = self.parent_gate_down(feat_parent)

            context_from_gp = feat_gp[grandparent_indices]

            feat_parent_enhanced = feat_parent + B_p_down * context_from_gp

            A_leaf_down, B_leaf_down, C_leaf, D_leaf = self.leaf_gate_down(x_leaf_f32)

            context_from_parent = feat_parent_enhanced[parent_indices]

            feat_leaf_enhanced = C_leaf * A_leaf_down * context_from_parent

            return self.output_proj(feat_leaf_enhanced).to(dtype)


class OctreeMLPBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm_leaf = nn.LayerNorm(dim)
        self.mlp_leaf = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )
        self.norm_parent = nn.LayerNorm(dim)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim)
        )

    def forward(self, x_leaf, octree_info):
        parent_indices = octree_info['parent_indices']
        num_parents = octree_info['num_parents']
        C = x_leaf.shape[1]

        x_local = self.mlp_leaf(self.norm_leaf(x_leaf))

        feat_parent = torch.zeros((num_parents, C), device=x_leaf.device, dtype=x_leaf.dtype)
        idx_p_expanded = parent_indices.unsqueeze(1).expand(-1, C)
        feat_parent.scatter_add_(0, idx_p_expanded, x_local)
        feat_parent = self.norm_parent(feat_parent)

        context_from_parent = feat_parent[parent_indices]

        x_out = context_from_parent

        return self.out_proj(x_out)


class OctreeConvBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.parent_dwconv = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)

    def forward(self, x_leaf, octree_info):
        parent_indices = octree_info['parent_indices']
        num_parents = octree_info['num_parents']
        C = x_leaf.shape[1]

        feat_parent = torch.zeros((num_parents, C), device=x_leaf.device, dtype=x_leaf.dtype)
        idx_p_expanded = parent_indices.unsqueeze(1).expand(-1, C)
        feat_parent.scatter_add_(0, idx_p_expanded, x_leaf)

        parent_counts = torch.bincount(parent_indices, minlength=num_parents).clamp_min(1)
        feat_parent = feat_parent / parent_counts.unsqueeze(1).to(x_leaf.dtype)

        parent_seq = feat_parent.transpose(0, 1).unsqueeze(0)
        parent_seq = self.parent_dwconv(parent_seq)
        parent_context = parent_seq.squeeze(0).transpose(0, 1)

        context_from_parent = parent_context[parent_indices]
        return x_leaf + context_from_parent


class OctreeSelfAttentionBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm_tokens = nn.LayerNorm(dim)
        num_heads = self._select_num_heads(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=0.0,
            batch_first=True
        )

    @staticmethod
    def _select_num_heads(dim):
        for h in (8, 4, 2, 1):
            if dim % h == 0:
                return h
        return 1

    def forward(self, x_leaf, octree_info):
        parent_indices = octree_info['parent_indices']
        num_parents = octree_info['num_parents']
        n_tokens, channels = x_leaf.shape
        if n_tokens == 0:
            return x_leaf

        sort_idx = torch.argsort(parent_indices)
        parent_sorted = parent_indices[sort_idx]
        x_sorted = x_leaf[sort_idx]

        counts = torch.bincount(parent_indices, minlength=num_parents)
        max_children = int(counts.max().item())
        if max_children == 0:
            return x_leaf

        starts = torch.cumsum(counts, dim=0) - counts
        positions = torch.arange(n_tokens, device=x_leaf.device) - starts[parent_sorted]

        padded = torch.zeros((num_parents, max_children, channels), device=x_leaf.device, dtype=x_leaf.dtype)
        valid_mask = torch.zeros((num_parents, max_children), device=x_leaf.device, dtype=torch.bool)
        padded[parent_sorted, positions] = x_sorted
        valid_mask[parent_sorted, positions] = True

        padded = self.norm_tokens(padded)
        attn_out, _ = self.attn(
            padded,
            padded,
            padded,
            key_padding_mask=~valid_mask,
            need_weights=False
        )

        out_sorted = attn_out[parent_sorted, positions]
        out = torch.zeros_like(x_leaf)
        out[sort_idx] = out_sorted
        return x_leaf + out


class LearnableOctreeEncoder(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: Union[int, Tuple[int, ...]] = 3,
                 stride: Union[int, Tuple[int, ...]] = 1,
                 groot_hidden: int = 128,
                 target_sparsity: float = 0.4,
                 enable_octree: bool = True,
                 enable_groot: bool = True,
                 groot_block_type: str = 'tree_ssm'):
        super().__init__()

        self.enable_octree = enable_octree
        self.enable_groot = enable_groot
        self.groot_block_type = groot_block_type
        valid_block_types = {'tree_ssm', 'tree_ssm_only', 'mlp', 'conv', 'attention'}
        if self.groot_block_type not in valid_block_types:
            raise ValueError(f"Unsupported groot_block_type: {self.groot_block_type}. Expected one of {sorted(valid_block_types)}")

        self.use_full_mask = (self.groot_block_type == 'tree_ssm_only')

        if isinstance(kernel_size, int):
            pad = (kernel_size - 1) // 2
        else:
            pad = tuple((k - 1) // 2 for k in kernel_size)

        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding=pad, bias=False)
        self.norm1 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act1 = nn.LeakyReLU(inplace=True)

        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size, 1, padding=pad, bias=False)
        self.norm2 = nn.InstanceNorm3d(out_channels, affine=True)
        self.act2 = nn.LeakyReLU(inplace=True)

        if isinstance(stride, int):
            should_downsample = (stride > 1)
        else:
            should_downsample = any(s > 1 for s in stride)

        if should_downsample:
            self.temp_downsample = nn.MaxPool3d(kernel_size=stride, stride=stride)

        else:
            self.temp_downsample = nn.Identity()

        self.sparse_projection = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size, 1, padding=pad, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(inplace=True)
        )

        if self.enable_octree:
            if not self.use_full_mask:
                self.structure_learner = RecursiveStructureLearner(
                    in_channels=out_channels,
                    target_sparsity=target_sparsity,
                )
            else:
                self.structure_learner = None

            if self.enable_groot:
                if self.groot_block_type == 'mlp':
                    self.gated_groot = OctreeMLPBlock(out_channels)
                elif self.groot_block_type == 'conv':
                    self.gated_groot = OctreeConvBlock(out_channels)
                elif self.groot_block_type == 'attention':
                    self.gated_groot = OctreeSelfAttentionBlock(out_channels)
                else:
                    self.gated_groot = GatedTreeGrootBlock(out_channels)

                self.zero_conv = nn.Linear(out_channels, out_channels)

                nn.init.normal_(self.zero_conv.weight, mean=0, std=1e-3)
                nn.init.constant_(self.zero_conv.bias, 0.5)

                self.aux_head = nn.Linear(out_channels, 1)
                self.aux_loss_fn = nn.BCEWithLogitsLoss()

                self.project_up = nn.Conv3d(out_channels, in_channels, kernel_size=1, bias=False)

        else:
            self.structure_learner = None
            self.interaction = None

        self.final_downsample = nn.Sequential(

            nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding=pad, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(inplace=True),

            nn.Conv3d(out_channels, out_channels, kernel_size, 1, padding=pad, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(inplace=True)
        )

    def forward(self, x, hard_threshold=0.5, gt_mask=None):
        x_down = self.temp_downsample(x)

        x2 = self.sparse_projection(x_down)

        if not self.enable_octree:
            dummy_loss = torch.tensor(0.0, device=x.device)
            dummy_ratio = torch.tensor(1.0, device=x.device)
            return self.final_downsample(x), dummy_loss, dummy_ratio, dummy_loss

        if self.use_full_mask:
            mask = torch.ones((x2.shape[0], 1, *x2.shape[2:]), device=x2.device, dtype=torch.bool)
            sparsity_loss = torch.tensor(0.0, device=x.device)
            current_ratio = torch.tensor(1.0, device=x.device)
        else:
            mask, _, sparsity_loss, current_ratio = self.structure_learner(x2, hard_threshold=hard_threshold, gt_mask=gt_mask)

        octree_info = TopDownDynamicOctreeBuilder.build_dynamic_octree(mask)

        if octree_info['num_leaves'] == 0:
            return x2, sparsity_loss, current_ratio, 0.0

        leaf_indices = octree_info['leaf_indices']
        b, z, y, x_coords = leaf_indices[:, 0], leaf_indices[:, 1], leaf_indices[:, 2], leaf_indices[:, 3]

        x2_perm = x2.permute(0, 2, 3, 4, 1)
        leaf_features = x2_perm[b, z, y, x_coords]

        enhanced_features = self.gated_groot(leaf_features, octree_info)

        aux_loss = 0.0
        if self.training and gt_mask is not None:
            enhanced_dense = torch.zeros_like(x2_perm)
            enhanced_dense[b, z, y, x_coords] = enhanced_features

            aux_logits = self.aux_head(enhanced_dense)

            aux_logits = aux_logits.permute(0, 4, 1, 2, 3)

            target_shape = aux_logits.shape[2:]
            if gt_mask.shape[2:] != target_shape:
                gt_mask_down = F.interpolate(gt_mask.float(), size=target_shape, mode='nearest')
            else:
                gt_mask_down = gt_mask

            aux_loss = self.aux_loss_fn(aux_logits, gt_mask_down)

            self.aux_loss = aux_loss

        gating_signal = self.zero_conv(enhanced_features)

        sparse_dense_low = torch.zeros_like(x2_perm)
        sparse_dense_low[b, z, y, x_coords] = gating_signal

        sparse_dense_low = sparse_dense_low.permute(0, 4, 1, 2, 3)

        scale_factor = tuple(self.conv1.stride)

        sparse_proj = self.project_up(sparse_dense_low)

        sparse_high_res = F.interpolate(sparse_proj, size=x.shape[2:], mode='trilinear', align_corners=False)

        x_enhanced = x + sparse_high_res

        out = self.final_downsample(x_enhanced)

        if not self.training:
            aux_loss = 0.0

        return out, sparsity_loss, current_ratio, aux_loss
