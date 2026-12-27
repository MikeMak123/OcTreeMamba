import torch
import torch.nn as nn
import torch.nn.functional as F


class RecursiveStructureLearner(nn.Module):
    def __init__(self, in_channels, embed_dim=16, target_sparsity=0.05, sparsity_weight=1.0):
        super().__init__()

        self.register_buffer('target_sparsity', torch.tensor(float(target_sparsity)))
        self.register_buffer('sparsity_weight', torch.tensor(float(sparsity_weight)))
        self.register_buffer('current_tau', torch.tensor(1.0))

        self.fine_predictor = nn.Sequential(
            nn.Conv3d(in_channels, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(embed_dim),
            nn.ReLU(inplace=True),
            nn.Conv3d(embed_dim, 2, kernel_size=1)
        )

        self.coarse_predictor = nn.Sequential(
            nn.Conv3d(in_channels, embed_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(embed_dim),
            nn.ReLU(inplace=True),
            nn.Conv3d(embed_dim, 2, kernel_size=1)
        )

        self.bce_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(10.0))

    def forward(self, x, gt_mask=None, hard_threshold=0.5):
        x_coarse = F.max_pool3d(x, kernel_size=2, stride=2)

        logits_coarse = self.coarse_predictor(x_coarse)

        if self.training:
            mask_coarse = F.gumbel_softmax(logits_coarse, tau=self.current_tau, hard=True, dim=1)[:, 1:2]
        else:
            mask_coarse = (F.softmax(logits_coarse, dim=1)[:, 1:2] > 0.5).float()

        logits_fine = self.fine_predictor(x)

        if self.training:
            mask_fine_raw = F.gumbel_softmax(logits_fine, tau=self.current_tau, hard=True, dim=1)[:, 1:2]
        else:
            mask_fine_raw = (F.softmax(logits_fine, dim=1)[:, 1:2] > hard_threshold).float()

        mask_coarse_up = F.interpolate(mask_coarse, size=x.shape[2:], mode='nearest')

        mask_final = mask_fine_raw * mask_coarse_up

        loss = torch.tensor(0.0, device=x.device)
        current_ratio = torch.mean(mask_final)

        if self.training:
            if gt_mask is not None:
                with torch.no_grad():
                    dilated_gt = F.max_pool3d(gt_mask.float(), kernel_size=3, stride=1, padding=1)

                    target_mask = F.adaptive_max_pool3d(dilated_gt, output_size=x.shape[2:])

                loss = self.sparsity_weight * self.bce_loss(logits_fine[:, 1], target_mask.squeeze(1))
            else:
                loss =  F.mse_loss(current_ratio, self.target_sparsity)

        return mask_final, mask_final, loss, current_ratio
