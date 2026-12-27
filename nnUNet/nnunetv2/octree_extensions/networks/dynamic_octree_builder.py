import torch
import torch.nn as nn


class TopDownDynamicOctreeBuilder:
    @staticmethod
    def build_dynamic_octree(mask):
        B, _, D, H, W = mask.shape
        device = mask.device

        indices = torch.nonzero(mask)

        if indices.shape[0] == 0:
            return {
                'leaf_indices': torch.empty((0, 4), dtype=torch.long, device=device),
                'parent_indices': torch.empty((0,), dtype=torch.long, device=device),
                'unique_parents': torch.empty((0, 4), dtype=torch.long, device=device),
                'grandparent_indices': torch.empty((0,), dtype=torch.long, device=device),
                'unique_grandparents': torch.empty((0, 4), dtype=torch.long, device=device),
                'num_leaves': 0, 'num_parents': 0, 'num_grandparents': 0
            }

        leaf_coords = indices[:, [0, 2, 3, 4]]

        b_idx = leaf_coords[:, 0]
        z_blk = leaf_coords[:, 1] // 2
        y_blk = leaf_coords[:, 2] // 2
        x_blk = leaf_coords[:, 3] // 2

        scale_h = H // 2 + 1
        scale_w = W // 2 + 1

        block_keys = b_idx * (D * scale_h * scale_w) + \
                     z_blk * (scale_h * scale_w) + \
                     y_blk * (scale_w) + \
                     x_blk

        sort_idx = torch.argsort(block_keys)

        leaf_coords = leaf_coords[sort_idx]

        parent_coords = leaf_coords.clone()
        parent_coords[:, 1:] = parent_coords[:, 1:] // 2

        unique_parents, inverse_indices = torch.unique(parent_coords, sorted=True, return_inverse=True, dim=0)

        grandparent_coords = unique_parents.clone()
        grandparent_coords[:, 1:] = grandparent_coords[:, 1:] // 2

        unique_grandparents, grandparent_indices = torch.unique(grandparent_coords, sorted=True, return_inverse=True, dim=0)

        return {
            'leaf_indices': leaf_coords,
            'parent_indices': inverse_indices,
            'unique_parents': unique_parents,

            'grandparent_indices': grandparent_indices,
            'unique_grandparents': unique_grandparents,

            'num_leaves': leaf_coords.shape[0],
            'num_parents': unique_parents.shape[0],
            'num_grandparents': unique_grandparents.shape[0]
        }
