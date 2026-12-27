import torch
import pydoc
from typing import Union, List
import numpy as np
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.helpers import dummy_context
from torch import autocast
from torch._dynamo import OptimizedModule
from nnunetv2.octree_extensions.networks.learnable_octree_unet import LearnableOctreeUNet
import math
from torch.optim.lr_scheduler import _LRScheduler

class DifferentialPolyLRScheduler(_LRScheduler):
    def __init__(self, optimizer, max_epochs, exponent=0.9, last_epoch=-1):
        self.max_epochs = max_epochs
        self.exponent = exponent
        super().__init__(optimizer, last_epoch)

    def get_lr(self):

        if self.last_epoch >= self.max_epochs:
            return [0.0 for _ in self.base_lrs]

        progress = self.last_epoch / self.max_epochs

        progress = min(max(progress, 0.0), 1.0)

        factor = (1 - progress) ** self.exponent
        return [base_lr * factor for base_lr in self.base_lrs]

    def step(self, epoch=None):

        if epoch is None:
            epoch = self.last_epoch + 1

        self.last_epoch = epoch

        factor = (1 - self.last_epoch / self.max_epochs) ** self.exponent
        if self.last_epoch >= self.max_epochs:
            factor = 0.0

        for param_group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            param_group['lr'] = base_lr * factor

class nnUNetTrainerLearnableOctree(nnUNetTrainer):

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)

        self.initial_lr = 2e-3
        self.weight_decay = 3e-5
        self.oversample_foreground_percent = 0.33
        self.num_iterations_per_epoch = 250
        self.num_val_iterations_per_epoch = 50

        self.num_epochs = 500

        self.enable_deep_supervision = True

    def _do_i_compile(self):
        return False

    def load_checkpoint(self, filename_or_checkpoint: Union[dict, str]) -> None:
        if not self.was_initialized:
            self.initialize()

        if isinstance(filename_or_checkpoint, str):

            checkpoint = torch.load(filename_or_checkpoint, map_location=self.device, weights_only=False)
        else:
            checkpoint = filename_or_checkpoint

        if 'optimizer_state' in checkpoint:
            current_num_params = len(self.optimizer.param_groups[0]['params'])
            checkpoint_num_params = len(checkpoint['optimizer_state']['param_groups'][0]['params'])

            if current_num_params != checkpoint_num_params:
                self.print_to_log_file(f"WARNING: Optimizer parameter count mismatch! Current: {current_num_params}, Checkpoint: {checkpoint_num_params}.")
                self.print_to_log_file("Dropping optimizer state from checkpoint to avoid crash. Training will resume with fresh optimizer state.")

                checkpoint['optimizer_state'] = self.optimizer.state_dict()

        new_state_dict = {}
        for k, value in checkpoint['network_weights'].items():
            key = k
            if key not in self.network.state_dict().keys() and key.startswith('module.'):
                key = key[7:]

            if 'groot_alpha' in key and key not in self.network.state_dict().keys():
                continue

            new_state_dict[key] = value

        self.my_init_kwargs = checkpoint['init_args']
        self.current_epoch = checkpoint['current_epoch']

        self.print_to_log_file(f"DEBUG: Loaded Checkpoint. current_epoch={self.current_epoch}. (If this >= num_epochs/1000, training will finish immediately)")

        self.logger.load_checkpoint(checkpoint['logging'])
        self._best_ema = checkpoint['_best_ema']
        self.inference_allowed_mirroring_axes = checkpoint[
            'inference_allowed_mirroring_axes'] if 'inference_allowed_mirroring_axes' in checkpoint.keys() else self.inference_allowed_mirroring_axes

        target_net = self.network
        if self.is_ddp:
            target_net = target_net.module

        if isinstance(target_net, OptimizedModule):
            target_net = target_net._orig_mod

        try:

            load_res = target_net.load_state_dict(new_state_dict, strict=False)
        except RuntimeError as e:
             self.print_to_log_file(f"CRITICAL ERROR loading state_dict (Shape Mismatch?): {e}")
             raise e

        if load_res is not None:
            missing = load_res.missing_keys
            unexpected = load_res.unexpected_keys

            if len(missing) > 0 or len(unexpected) > 0:
                self.print_to_log_file("=" * 60)
                self.print_to_log_file("CRITICAL: CHECKPOINT ARCHITECTURE MISMATCH DETECTED")
                self.print_to_log_file("Strict Mode is ENABLED. Aborting training.")
                self.print_to_log_file("=" * 60)

                if len(missing) > 0:
                    self.print_to_log_file(f"\n[MISSING KEYS] ({len(missing)} parameters found in Model but NOT in Checkpoint):")
                    for k in missing:
                        self.print_to_log_file(f"  - {k}")

                if len(unexpected) > 0:
                    self.print_to_log_file(f"\n[UNEXPECTED KEYS] ({len(unexpected)} parameters found in Checkpoint but NOT in Model):")
                    for k in unexpected:
                        self.print_to_log_file(f"  - {k}")

                self.print_to_log_file("\nPLEASE FIX THE ARCHITECTURE OR CHECKPOINT.")
                raise RuntimeError("Strict Architecture Check Failed. See log for details.")

        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        if self.grad_scaler is not None:
            if checkpoint['grad_scaler_state'] is not None:
                self.grad_scaler.load_state_dict(checkpoint['grad_scaler_state'])

    @staticmethod
    def build_network_architecture(architecture_class_name: str,
                                   arch_init_kwargs: dict,
                                   arch_init_kwargs_req_import: list,
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> torch.nn.Module:

        architecture_kwargs = dict(**arch_init_kwargs)

        target_sparsity = 0.25

        import os
        if 'OCTREE_TARGET_SPARSITY' in os.environ:
             try:
                 target_sparsity = float(os.environ['OCTREE_TARGET_SPARSITY'])
                 print(f"Configuration: Overriding target_sparsity from ENV: {target_sparsity}")
             except ValueError:
                 print(f"WARNING: Invalid OCTREE_TARGET_SPARSITY '{os.environ['OCTREE_TARGET_SPARSITY']}'. Using default: {target_sparsity}")
        else:
             print(f"Configuration: Using default target_sparsity: {target_sparsity}")

        architecture_kwargs['target_sparsity'] = target_sparsity

        use_aux_decay = True
        if 'OCTREE_AUX_DECAY' in os.environ:
             try:
                 val = int(os.environ['OCTREE_AUX_DECAY'])
                 use_aux_decay = (val == 1)
                 if use_aux_decay:
                     print("Configuration: ENABLED Aux Loss Decay (Multi-organ heuristic)")
                 else:
                     print("Configuration: DISABLED Aux Loss Decay (Uniform weights)")
             except ValueError:
                 print(f"WARNING: Invalid OCTREE_AUX_DECAY value. Using default: {use_aux_decay}")

        architecture_kwargs['use_aux_decay'] = use_aux_decay

        for ri in arch_init_kwargs_req_import:
            if architecture_kwargs[ri] is not None:
                architecture_kwargs[ri] = pydoc.locate(architecture_kwargs[ri])

        if 'deep_supervision' in architecture_kwargs:
            del architecture_kwargs['deep_supervision']

        if 'n_conv_per_stage_decoder' in architecture_kwargs:
            val = architecture_kwargs.pop('n_conv_per_stage_decoder')
            architecture_kwargs['num_conv_per_stage_decoder'] = val

        if 'initial_lr' in architecture_kwargs:
            del architecture_kwargs['initial_lr']
        if 'sparse_lr_ratio' in architecture_kwargs:
            del architecture_kwargs['sparse_lr_ratio']

        network = LearnableOctreeUNet(
            input_channels=num_input_channels,
            num_classes=num_output_channels,
            deep_supervision=enable_deep_supervision,
            **architecture_kwargs
        )

        if hasattr(network, 'initialize'):
            network.apply(network.initialize)

        return network

    def configure_optimizers(self):

        import os

        plan_ratio = self.configuration_manager.network_arch_init_kwargs.get('sparse_lr_ratio')
        plan_base_lr = self.configuration_manager.network_arch_init_kwargs.get('initial_lr')

        env_lr = os.environ.get('OCTREE_LR')

        if plan_base_lr is not None:
             self.initial_lr = float(plan_base_lr)
             self.print_to_log_file(f"Configuration (Plans): Overriding Base LR: {self.initial_lr}")
        elif env_lr is not None:
             try:
                self.initial_lr = float(env_lr)
                self.print_to_log_file(f"Configuration: Overriding Base LR from ENV: {self.initial_lr}")
             except ValueError:
                self.print_to_log_file(f"WARNING: Invalid OCTREE_LR env var. Keeping default {self.initial_lr}")

        if plan_ratio is not None:
            sparse_lr_multiplier = float(plan_ratio)
            self.print_to_log_file(f"Configuration (Plans): Using Sparse LR Ratio: {sparse_lr_multiplier}")

        else:
            sparse_lr_multiplier = 5.0

        sparse_lr = self.initial_lr * sparse_lr_multiplier

        backbone_params = []

        sparse_params = []
        zero_conv_params = []

        sparse_keywords = ["structure_learner", "gated_groot", "interaction", "dynamic_octree", "aux_head"]

        for name, param in self.network.named_parameters():
            if "zero_conv" in name:
                zero_conv_params.append(param)
            elif any(k in name for k in sparse_keywords):
                sparse_params.append(param)
            else:
                backbone_params.append(param)

        self.print_to_log_file(f"Optimizer Config (Differential LR):")
        self.print_to_log_file(f"  - Backbone: {len(backbone_params)} params, LR={self.initial_lr}, WD={self.weight_decay}")
        self.print_to_log_file(f"  - Sparse Mod (x{sparse_lr_multiplier}): {len(sparse_params)} params, LR={sparse_lr}, WD={self.weight_decay}")
        self.print_to_log_file(f"  - ZeroConv (x{sparse_lr_multiplier}): {len(zero_conv_params)} params, LR={sparse_lr}, WD=0.0")

        optimizer = torch.optim.SGD([
            {'params': backbone_params, 'lr': self.initial_lr, 'weight_decay': self.weight_decay},
            {'params': sparse_params,   'lr': sparse_lr,       'weight_decay': self.weight_decay},
            {'params': zero_conv_params,'lr': sparse_lr,       'weight_decay': 0.0}
        ], momentum=0.99, nesterov=True)

        lr_scheduler = DifferentialPolyLRScheduler(optimizer, self.num_epochs)

        return optimizer, lr_scheduler

    def on_train_start(self):

        self.print_to_log_file("Disabling torch.compile for LearnableOctreeUNet due to dynamic control flow.")

        if isinstance(self.network, torch._dynamo.eval_frame.OptimizedModule):
            self.print_to_log_file("Network was already compiled. Reverting to original module.")
            self.network = self.network._orig_mod

        self.enable_torch_compile = False

        super().on_train_start()

        if isinstance(self.network, torch._dynamo.eval_frame.OptimizedModule):
            self.print_to_log_file("Network was re-compiled by super().on_train_start(). Reverting AGAIN.")
            self.network = self.network._orig_mod

    def on_epoch_start(self):
        super().on_epoch_start()

        anneal_epochs = 60
        if self.current_epoch < anneal_epochs:
            cos_inner = math.pi * (self.current_epoch / anneal_epochs)
            new_tau = 0.4 + 0.5 * (1.0 - 0.4) * (1 + math.cos(cos_inner))
        else:
            new_tau = 0.4

        def update_tau(module):
            if hasattr(module, 'current_tau'):
                module.current_tau.fill_(new_tau)

        self.network.apply(update_tau)

        if self.current_epoch < 200:

            new_sparsity_weight = 0.01
        else:
            new_sparsity_weight = 0.0

        update_count = 0
        def update_sparsity_weight(module):
            nonlocal update_count

            if hasattr(module, 'sparsity_weight'):

                if isinstance(module.sparsity_weight, torch.Tensor):
                    module.sparsity_weight.fill_(new_sparsity_weight)
                else:
                    module.sparsity_weight = new_sparsity_weight
                update_count += 1

        self.network.apply(update_sparsity_weight)

        self.print_to_log_file(f"Epoch {self.current_epoch}: Updated Gumbel-Softmax tau to {new_tau:.4f}, Sparsity Weight to {new_sparsity_weight:.4f} (Updated {update_count} modules)")

    def on_train_epoch_start(self):
        super().on_train_epoch_start()

        if len(self.optimizer.param_groups) >= 2:
            backbone_lr = self.optimizer.param_groups[0]['lr']

            sparse_lr = self.optimizer.param_groups[1]['lr']
            self.print_to_log_file(f"Epoch {self.current_epoch} Differential LRs - Backbone: {backbone_lr:.6e}, Sparse/ZeroConv: {sparse_lr:.6e}")
        else:
            self.print_to_log_file(f"Epoch {self.current_epoch} LR: {self.optimizer.param_groups[0]['lr']:.6e}")

    def on_train_epoch_end(self, train_outputs: List[dict]):
        super().on_train_epoch_end(train_outputs)

        sparsity_values = [x['actual_sparsity'] for x in train_outputs if 'actual_sparsity' in x]

        if len(sparsity_values) > 0:
            avg_sparsity = np.mean(sparsity_values)
            self.print_to_log_file(f"Epoch {self.current_epoch}: Average Actual Sparsity: {avg_sparsity:.4f}")

        if self.current_epoch % 1 == 0:
             weights_found = []
             modules_checked = 0

             net = self.network
             if hasattr(net, 'module'): net = net.module
             if hasattr(net, '_orig_mod'): net = net._orig_mod

             for name, mod in net.named_modules():
                 if hasattr(mod, 'sparsity_weight'):
                     val = mod.sparsity_weight
                     if isinstance(val, torch.Tensor): val = val.item()
                     weights_found.append(val)
                     modules_checked += 1

             if len(weights_found) > 0:
                 unique_w = list(set(weights_found))
                 self.print_to_log_file(f"DEBUG: Active Sparsity Weights in Network: {unique_w} (Checked {modules_checked} modules)")
             else:
                 self.print_to_log_file("DEBUG: No modules with 'sparsity_weight' found in network!")

        keys_to_log = ['l_seg', 'l_sparse', 'l_aux']
        log_str = f"Epoch {self.current_epoch} Losses: "
        for k in keys_to_log:
             vals = [x[k] for x in train_outputs if k in x]
             if len(vals) > 0:
                 avg = np.mean(vals)
                 log_str += f"{k}={avg:.4f}, "
        self.print_to_log_file(log_str)

        net = self.network
        if hasattr(net, 'module'): net = net.module
        if hasattr(net, '_orig_mod'): net = net._orig_mod

        if hasattr(net, 'encoders') and len(net.encoders) > 0:

            for i, enc in enumerate(net.encoders):
                if hasattr(enc, 'zero_conv') and enc.zero_conv is not None:

                    weight_abs_mean = enc.zero_conv.weight.data.abs().mean().item()
                    weight_norm = torch.norm(enc.zero_conv.weight.data, p=2).item()

                    grad_norm = 0.0
                    if enc.zero_conv.weight.grad is not None:
                        grad_norm = torch.norm(enc.zero_conv.weight.grad, p=2).item()

                    bias_mean = enc.zero_conv.bias.data.abs().mean().item()

                    self.print_to_log_file(f"Epoch {self.current_epoch}: ZeroConv[Stage{i}] Stats - "
                                           f"Weight Mean: {weight_abs_mean:.6e}, "
                                           f"Weight Norm: {weight_norm:.4f}, "
                                           f"Grad Norm: {grad_norm:.4f}, "
                                           f"Bias Mean: {bias_mean:.6e}")

                    break

        self.monitor_gradients()

    def monitor_gradients(self):
        stats = []
        total_norm_sq = 0.0

        for name, param in self.network.named_parameters():
            if param.grad is not None:

                grad_data = param.grad.detach()
                grad_norm = grad_data.norm(2).item()
                total_norm_sq += grad_norm ** 2

                if self.current_epoch % 10 == 0:
                    grad_max = grad_data.abs().max().item()

                    status = "OK"
                    if grad_norm == 0: status = "VANISHED (ZERO)"
                    elif torch.isnan(grad_data).any(): status = "NAN"
                    elif torch.isinf(grad_data).any(): status = "EXPLODED (INF)"

                    stats.append({
                        "name": name,
                        "norm": grad_norm,
                        "max": grad_max,
                        "status": status
                    })

        global_norm = total_norm_sq ** 0.5
        self.print_to_log_file(f"Epoch {self.current_epoch}: Global Gradient Norm: {global_norm:.4f}")

        if self.current_epoch % 10 == 0:
            self.print_to_log_file(f"\n--- Gradient Report (Epoch {self.current_epoch}) ---")
            issues_found = False
            for s in stats:

                if s["status"] != "OK" or s["norm"] > 20 or s["norm"] < 1e-4:
                    self.print_to_log_file(f"[{s['status']}] Layer: {s['name']} | Norm: {s['norm']:.6e} | Max: {s['max']:.6e}")
                    issues_found = True

            if not issues_found:
                self.print_to_log_file("All layer gradients within normal range.")
            self.print_to_log_file("--------------------------------------------------")

    def train_step(self, batch: dict) -> dict:
        data = batch['data']
        target = batch['target']

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)

        gt_mask = None
        if isinstance(target, list):
            gt_labels = target[0]
        else:
            gt_labels = target

        gt_mask = (gt_labels > 0).float()

        if gt_mask.shape[1] > 1:
            gt_mask = gt_mask.max(dim=1, keepdim=True)[0]

        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():

            output = self.network(data, gt_mask=gt_mask)

            l_seg = self.loss(output, target)

            l_sparsity = 0.0
            l_aux = 0.0

            l_sparsity = self.network.get_sparsity_loss()

            if hasattr(self.network, 'get_aux_loss'):
                l_aux = self.network.get_aux_loss()
            else:

                net = self.network
                if hasattr(net, 'module'): net = net.module
                if hasattr(net, '_orig_mod'): net = net._orig_mod
                for enc in net.encoders:
                    if hasattr(enc, 'aux_loss'):
                        l_aux += enc.aux_loss

            lambda_sparsity = 0.1
            lambda_aux = 1.0

            lambda_aux *= 0.5

            l = l_seg + lambda_sparsity * l_sparsity + lambda_aux * l_aux

            loss_seg_val = l_seg.item() if isinstance(l_seg, torch.Tensor) else l_seg
            loss_sparse_val = l_sparsity.item() if isinstance(l_sparsity, torch.Tensor) else l_sparsity
            loss_aux_val = l_aux.item() if isinstance(l_aux, torch.Tensor) else l_aux

        if self.grad_scaler is not None:
            self.grad_scaler.scale(l).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 6)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            l.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 6)
            self.optimizer.step()

        with torch.no_grad():
            for name, module in self.network.named_modules():
                if name.endswith('zero_conv'):
                    if hasattr(module, 'bias') and module.bias is not None:
                        module.bias.data.clamp_(min=0.0)
                    if hasattr(module, 'weight') and module.weight is not None:
                        module.weight.data.clamp_(min=0.0)

        actual_sparsity = 0.0
        net = self.network
        if hasattr(net, 'module'):
            net = net.module
        if hasattr(net, '_orig_mod'):
            net = net._orig_mod

        if hasattr(net, 'current_actual_sparsity') and net.current_actual_sparsity:
             actual_sparsity = torch.mean(torch.stack(net.current_actual_sparsity)).item()

        return {
            'loss': l.detach().cpu().numpy(),
            'l_seg': loss_seg_val,
            'l_sparse': loss_sparse_val,
            'l_aux': loss_aux_val,
            'actual_sparsity': actual_sparsity
        }
