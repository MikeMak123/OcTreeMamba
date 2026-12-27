# OcTreeMamba extensions

OcTreeMamba uses a dense 3D U-Net with a sparse tree branch inside its encoder stages. Structure predictions select active voxels; the dynamic builder maps them to parent and grandparent nodes. The Tree-SSM block performs gated bottom-up aggregation and top-down propagation, and the enhanced features are scattered back to the dense grid. Standard nnU-Net preprocessing and sliding-window inference are retained.

The four network files contain the model. `training/nnUNetTrainerLearnableOctree.py` provides the trainer, and `experiment_planning/octree_planner.py` adds its configurations to the nnU-Net plans. See the [repository README](../../../README.md) for installation and commands.

## Primary models

The primary models are `Learnable_Octree_bottleneck_2x` and `Learnable_octree_2x`. Use their exact nnU-Net configuration names in training and inference commands:

| Paper model | Configuration | Octree placement |
| --- | --- | --- |
| `OcTreeMamba_Bot` | `3d_fullres_learnable_octree_bottleneck_2x` | Bottleneck only |
| `OcTreeMamba_Enc` | `3d_fullres_learnable_octree_2x` | All encoder stages |

Both configurations use `nnUNetTrainerLearnableOctree` and the gated Tree-SSM with learned structure pruning.

## Checkpoint compatibility

Network and trainer class names are preserved. The encoder retains `conv1`, `norm1`, `conv2`, and `norm2` parameter entries for compatibility with existing checkpoint weights and optimizer parameter groups. These layers are not evaluated by the current forward path; feature extraction uses `sparse_projection` and `final_downsample`.
