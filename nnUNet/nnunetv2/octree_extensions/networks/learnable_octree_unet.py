import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Union, Type, List, Tuple

from dynamic_network_architectures.building_blocks.simple_conv_blocks import StackedConvBlocks
from dynamic_network_architectures.building_blocks.helper import get_matching_convtransp
from dynamic_network_architectures.initialization.weight_init import InitWeights_He
from dynamic_network_architectures.architectures.unet import PlainConvUNet

from .learnable_octree_encoder import LearnableOctreeEncoder


class LearnableOctreeUNet(nn.Module):
    def __init__(self,
                 input_channels: int,
                 num_classes: int,
                 n_stages: int,
                 features_per_stage: Union[int, List[int], Tuple[int, ...]],
                 conv_op: Type[nn.modules.conv._ConvNd],
                 kernel_sizes: Union[int, List[int], Tuple[int, ...]],
                 strides: Union[int, List[int], Tuple[int, ...]],
                 n_conv_per_stage: Union[int, List[int], Tuple[int, ...]],
                 num_conv_per_stage_decoder: Union[int, List[int], Tuple[int, ...]],
                 conv_bias: bool = False,
                 norm_op: Union[Type[nn.Module], None] = None,
                 norm_op_kwargs: dict = None,
                 dropout_op: Union[Type[nn.modules.dropout._DropoutNd], None] = None,
                 dropout_op_kwargs: dict = None,
                 nonlin: Union[Type[nn.Module], None] = None,
                 nonlin_kwargs: dict = None,
                 deep_supervision: bool = False,
                 stem_channels: int = None,
                 octree_stages: Union[str, List[int]] = 'all',
                 enable_groot: bool = True,
                 target_sparsity: float = 0.25,
                 use_aux_decay: bool = False,
                 groot_block_type: str = 'tree_ssm'
                 ):
        super().__init__()
        self.num_classes = num_classes
        self.deep_supervision = deep_supervision
        self.current_sparsity_loss = 0.0
        self.use_aux_decay = use_aux_decay

        if isinstance(n_conv_per_stage, int):
            n_conv_per_stage = [n_conv_per_stage] * n_stages
        if isinstance(num_conv_per_stage_decoder, int):
            num_conv_per_stage_decoder = [num_conv_per_stage_decoder] * (n_stages - 1)
        if isinstance(features_per_stage, int):
            features_per_stage = [features_per_stage] * n_stages
        if isinstance(strides, int):
            strides = [strides] * n_stages

        self.encoders = nn.ModuleList()
        self.encoder_strides = strides

        for s in range(n_stages):
            if s == 0:
                input_ch = input_channels
            else:
                input_ch = features_per_stage[s-1]

            output_ch = features_per_stage[s]
            stride = strides[s]
            kernel_size = kernel_sizes[s]

            stage_enable_octree = False
            if octree_stages == 'all':
                stage_enable_octree = True
            elif octree_stages == 'bottleneck':
                if s == n_stages - 1:
                    stage_enable_octree = True
            elif isinstance(octree_stages, (list, tuple)):
                if s in octree_stages:
                    stage_enable_octree = True

            encoder_stage = LearnableOctreeEncoder(
                in_channels=input_ch,
                out_channels=output_ch,
                kernel_size=kernel_size,
                stride=stride,
                groot_hidden=output_ch // 2,
                target_sparsity=target_sparsity,
                enable_octree=stage_enable_octree,
                enable_groot=enable_groot,
                groot_block_type=groot_block_type
            )
            self.encoders.append(encoder_stage)

        self.decoders = nn.ModuleList()

        for s in range(n_stages - 1):
            input_ch = features_per_stage[-(s+1)]
            skip_ch = features_per_stage[-(s+2)]
            output_ch = skip_ch

            conv_transp_class = get_matching_convtransp(conv_op=conv_op)

            upsample = conv_transp_class(
                in_channels=input_ch,
                out_channels=output_ch,
                kernel_size=strides[-(s+1)],
                stride=strides[-(s+1)],
                bias=conv_bias
            )

            conv_blocks = StackedConvBlocks(
                num_convs=num_conv_per_stage_decoder[s],
                conv_op=conv_op,
                input_channels=2 * skip_ch,
                output_channels=output_ch,
                kernel_size=kernel_sizes[-(s+2)],
                initial_stride=1,
                conv_bias=conv_bias,
                norm_op=norm_op,
                norm_op_kwargs=norm_op_kwargs,
                dropout_op=dropout_op,
                dropout_op_kwargs=dropout_op_kwargs,
                nonlin=nonlin,
                nonlin_kwargs=nonlin_kwargs
            )

            self.decoders.append(nn.ModuleList([upsample, conv_blocks]))

        self.seg_outputs = nn.ModuleList()
        for s in range(n_stages - 1):
            ch = features_per_stage[-(s+2)]
            self.seg_outputs.append(conv_op(ch, num_classes, 1, 1, 0, 1, 1, bias=True))

        self.apply(InitWeights_He(1e-2))

    def forward(self, x, gt_mask=None):
        self.current_sparsity_loss = 0.0

        self.current_aux_loss = 0.0
        self.current_actual_sparsity = []
        skips = []

        for i, enc in enumerate(self.encoders):
            x, sp_loss, ratio, aux_loss = enc(x, gt_mask=gt_mask)
            self.current_sparsity_loss += sp_loss

            if self.use_aux_decay:
                weight = 1.0 / (2 ** i)
            else:
                weight = 1.0

            self.current_aux_loss += weight * aux_loss

            self.current_actual_sparsity.append(ratio)
            skips.append(x)

        res = x
        outputs = []

        for i, (upsample, conv_blocks) in enumerate(self.decoders):
            res = upsample(res)

            skip = skips[-(i+2)]

            if res.shape[2:] != skip.shape[2:]:
                sk_size = skip.shape[2:]
                res_size = res.shape[2:]

                d_diff = sk_size[0] - res_size[0]
                h_diff = sk_size[1] - res_size[1]
                w_diff = sk_size[2] - res_size[2]

                pad = (w_diff // 2, w_diff - w_diff // 2,
                       h_diff // 2, h_diff - h_diff // 2,
                       d_diff // 2, d_diff - d_diff // 2)

                res = F.pad(res, pad)

            res = torch.cat((res, skip), dim=1)

            res = conv_blocks(res)

            outputs.append(self.seg_outputs[i](res))

        if self.deep_supervision:
            return list(outputs[::-1])
        else:
            return outputs[-1]

    def get_sparsity_loss(self):
        return self.current_sparsity_loss

    def get_aux_loss(self):
        return self.current_aux_loss

    @property
    def decoder(self):
        return self
