<div align="center">

<h1>OcTreeMamba</h1>
<h3>Topology-Aware Mamba for 3D Medical Segmentation<br>via Octree Sparsification</h3>

<p><strong>Official implementation · IEEE BIBM 2026</strong></p>

<p>
Kaixiang Mai · Jiaqi Yu · Yuzhu Ji · Yiqun Zhang · Zhijie Wang · Haijun Zhang · Yiu-ming Cheung
</p>

<p>
  <a href="https://www3.cs.stonybrook.edu/~bibm2026/BIBM2026_Accepted_Papers.html"><img src="https://img.shields.io/badge/IEEE_BIBM-2026-2563eb" alt="IEEE BIBM 2026"></a>
  <a href="https://arxiv.org/abs/2611.07865"><img src="https://img.shields.io/badge/arXiv-2611.07865-b31b1b" alt="arXiv 2611.07865"></a>
  <img src="https://img.shields.io/badge/Framework-PyTorch-ee4c2c?logo=pytorch&amp;logoColor=white" alt="PyTorch implementation">
  <img src="https://img.shields.io/badge/nnU--Net-2.4.1-0f766e" alt="Based on nnU-Net 2.4.1">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-green" alt="Apache-2.0 license"></a>
</p>

<p>
  <a href="#overview">Overview</a> ·
  <a href="#main-models">Main Models</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#code-guide">Code Guide</a> ·
  <a href="#citation">Citation</a>
</p>

</div>

---

## Overview

**OcTreeMamba** combines learned anatomical sparsification, dynamic octree construction, and bidirectional Tree-SSM propagation for **3D medical image segmentation**. The octree preserves spatial connectivity while sparse feature interaction carries context between anatomical regions.

<p align="center">
  <img src="images/new_OcTreeMamba_structure3.0.png" alt="OcTreeMamba framework: overall architecture, octree encoder, structure learner, dynamic octree builder, and bidirectional Tree-SSM propagation" width="100%">
</p>

<p align="center"><em>OcTreeMamba framework and its topology-aware sparse feature propagation.</em></p>

- **Learn the structure.** Hierarchical gating and Gumbel-Softmax select active anatomical regions.
- **Build the topology.** A dynamic octree connects selected voxels to their parent and grandparent nodes.
- **Propagate the context.** Bidirectional Tree-SSM aggregates features from leaves to the root and broadcasts context back to the leaves.

<details>
<summary><strong>Read the abstract</strong></summary>

Accurate segmentation of 3D anatomical structures is crucial to medical image analysis. Recently, Mamba-based approaches have achieved promising segmentation performance in capturing long-range dependencies with linear-time computational complexity. However, heuristic selective scanning strategies inherently disrupt the intrinsic spatial hierarchy and increase computational redundancy, ignoring the inherent sparsity of 3D anatomical structures. To this end, we propose OcTreeMamba, a hierarchical framework that incorporates Octree structures into SSM, achieving 3D topology-aware long-range context feature propagation and integration. 
Specifically, a Structure Learner performs anatomy-adaptive structured sparsification through hierarchical gating and Gumbel-Softmax sampling, enabling differentiable selection of anatomical regions. The selected regions are subsequently organized by a Dynamic Octree Builder into a multi-level topology that preserves their hierarchical connectivity. Based on the constructed Octree, a bidirectional Tree-SSM propagates and integrates contextual features along connectivity-aware leaf--parent--root and root--parent--leaf trajectories. Extensive experiments on four benchmark datasets show that our proposed OcTreeMamba achieves competitive performance with respect to topological continuity and computational efficiency, particularly for recovering the complex structure on vascular datasets.

</details>

## Main Models

The two primary models are **`Learnable_Octree_bottleneck_2x`** and **`Learnable_octree_2x`**. Use the exact configuration names below with the nnU-Net command-line tools.

| Paper model | nnU-Net configuration | Octree placement |
| :--- | :--- | :--- |
| **OcTreeMamba_Bot** | `3d_fullres_learnable_octree_bottleneck_2x` | Bottleneck only |
| **OcTreeMamba_Enc** | `3d_fullres_learnable_octree_2x` | All encoder stages |

Both models use **`nnUNetTrainerLearnableOctree`** and **`OctreeExperimentPlanner`**.

The planner adds these two models to the standard nnU-Net plans and keeps the `3d_fullres` baseline.

## Quick Start

This checkout includes the **nnU-Net v2.4.1 base** and the OcTreeMamba extension. The bundled package declares Python ≥ 3.9 and PyTorch ≥ 2.1.2.

### 1. Install

Clone the repository, then install the bundled package in your Python environment:

```bash
git clone https://github.com/MikeMak123/OcTreeMamba.git
cd OcTreeMamba
python -m pip install -e ./nnUNet
```

### 2. Prepare the dataset

Set the three nnU-Net directories to locations on your machine:

```bash
export nnUNet_raw="/path/to/nnUNet_raw"
export nnUNet_preprocessed="/path/to/nnUNet_preprocessed"
export nnUNet_results="/path/to/nnUNet_results"
mkdir -p "$nnUNet_raw" "$nnUNet_preprocessed" "$nnUNet_results"
```

Prepare your images and labels following the [nnU-Net dataset format](nnUNet/documentation/dataset_format.md). Refer to the [path setup guide](nnUNet/documentation/setting_up_paths.md) for directory conventions.

The following examples use **dataset ID `1`** and **fold `0`**. Replace these with the dataset and fold you want to run.

### 3. Plan and preprocess

Generate the OcTreeMamba plans and preprocess both primary configurations:

```bash
nnUNetv2_plan_and_preprocess -d 1 -pl OctreeExperimentPlanner \
  -c 3d_fullres_learnable_octree_bottleneck_2x 3d_fullres_learnable_octree_2x
```

### 4. Train

> **Reproducibility Note**
>
> This repository provides the official implementation of OcTreeMamba, along with reference training configurations for both model variants. The released configurations may differ from the exact experimental settings used in the paper, including training schedules and dataset-specific hyperparameters. Consequently, reproduced results may vary from those reported in the paper.

**Learnable_Octree_bottleneck_2x — bottleneck only**

```bash
nnUNetv2_train 1 3d_fullres_learnable_octree_bottleneck_2x 0 \
  -tr nnUNetTrainerLearnableOctree
```

**Learnable_octree_2x — all encoder stages**

```bash
nnUNetv2_train 1 3d_fullres_learnable_octree_2x 0 \
  -tr nnUNetTrainerLearnableOctree
```

### 5. Predict

Choose the configuration that matches your trained checkpoint. The bottleneck model uses:

```bash
nnUNetv2_predict -i INPUT_FOLDER -o OUTPUT_FOLDER -d 1 \
  -c 3d_fullres_learnable_octree_bottleneck_2x \
  -tr nnUNetTrainerLearnableOctree -f 0 -chk checkpoint_final.pth
```

For the full-encoder model:

```bash
nnUNetv2_predict -i INPUT_FOLDER -o OUTPUT_FOLDER -d 1 \
  -c 3d_fullres_learnable_octree_2x \
  -tr nnUNetTrainerLearnableOctree -f 0 -chk checkpoint_final.pth
```

Replace `INPUT_FOLDER` and `OUTPUT_FOLDER` with your image and prediction directories.

<details>
<summary><strong>Run the nnU-Net baseline</strong></summary>

The nnU-Net baseline uses the `3d_fullres` configuration in the same plans file:

```bash
nnUNetv2_preprocess -d 1 -c 3d_fullres
nnUNetv2_train 1 3d_fullres 0 -tr nnUNetTrainer
```

</details>

## Code Guide

The OcTreeMamba implementation is under [`octree_extensions`](nnUNet/nnunetv2/octree_extensions):

```text
nnUNet/nnunetv2/octree_extensions/
├── networks/
│   ├── structure_learner.py          # Hierarchical structure prediction
│   ├── dynamic_octree_builder.py     # Dynamic tree construction
│   ├── learnable_octree_encoder.py   # Sparse tree interaction and feature fusion
│   └── learnable_octree_unet.py      # Encoder, decoder, and segmentation heads
├── experiment_planning/
│   └── octree_planner.py             # OcTreeMamba_Bot and OcTreeMamba_Enc
└── training/
    └── nnUNetTrainerLearnableOctree.py
```

| Resource | Description |
| :--- | :--- |
| [Extension guide](nnUNet/nnunetv2/octree_extensions/README.md) | Model configurations |
| [Dataset format](nnUNet/documentation/dataset_format.md) | Organizing input images and segmentation labels |
| [Path setup](nnUNet/documentation/setting_up_paths.md) | Configuring data, preprocessing, and result directories |
| [nnU-Net documentation](nnUNet/readme.md) | Documentation for the bundled base framework |

## Citation

If you use OcTreeMamba in your research, please cite our [IEEE BIBM 2026 paper](https://arxiv.org/abs/2611.07865).

```bibtex
@inproceedings{mai2026octreemamba,
  author    = {Mai, Kaixiang and Yu, Jiaqi and Ji, Yuzhu and Zhang, Yiqun and Wang, Zhijie and Zhang, Haijun and Cheung, Yiu-ming},
  title     = {{OcTreeMamba}: Topology-Aware {Mamba} for {3D} Medical Segmentation via Octree Sparsification},
  booktitle = {2026 IEEE International Conference on Bioinformatics and Biomedicine (BIBM)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2611.07865}
}
```

Please also cite nnU-Net when using its framework; the citation is provided in the [bundled nnU-Net README](nnUNet/readme.md).

## License

The source code in this repository is available under the [Apache License 2.0](LICENSE). The bundled nnU-Net framework retains its original copyright and [Apache-2.0 license](nnUNet/LICENSE).

## Acknowledgments

We thank the authors of [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) for the preprocessing, training, and inference framework used in OcTreeMamba.
