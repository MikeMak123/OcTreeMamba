from copy import deepcopy

from batchgenerators.utilities.file_and_folder_operations import join, load_json, save_json
from nnunetv2.experiment_planning.experiment_planners.default_experiment_planner import ExperimentPlanner
from nnunetv2.paths import nnUNet_preprocessed


class OctreeExperimentPlanner(ExperimentPlanner):
    def plan_experiment(self):
        plans = super().plan_experiment()
        if self._add_octree_configurations_to_plans(plans):
            path = join(nnUNet_preprocessed, self.dataset_name, self.plans_identifier + '.json')
            save_json(plans, path, sort_keys=False)
        return plans

    def _add_octree_configurations_to_plans(self, plans):
        configs = plans['configurations']
        prefix = '3d_fullres_learnable_octree'
        previous = [name for name in configs if name == prefix or name.startswith(prefix + '_')]
        for name in previous:
            del configs[name]

        if '3d_fullres' not in configs:
            return bool(previous)

        encoder = self._build_encoder_config(configs['3d_fullres'])
        bottleneck = deepcopy(encoder)
        bottleneck['architecture']['arch_kwargs']['octree_stages'] = 'bottleneck'
        bottleneck['description'] = 'OcTreeMamba_Bot'
        configs['3d_fullres_learnable_octree_bottleneck_2x'] = bottleneck
        configs['3d_fullres_learnable_octree_2x'] = encoder
        return True

    @staticmethod
    def _build_encoder_config(base_config):
        config = deepcopy(base_config)

        base_arch = base_config.get('architecture', {})
        base_kwargs = base_arch.get('arch_kwargs', {})

        n_stages = base_kwargs.get('n_stages', 6)
        features_per_stage = base_kwargs.get('features_per_stage', (32, 64, 128, 256, 320, 320))
        strides = base_kwargs.get('strides', [[1, 1, 1]] + [[2, 2, 2]] * (n_stages - 1))
        kernel_sizes = base_kwargs.get('kernel_sizes', [[3, 3, 3]] * n_stages)
        n_conv_per_stage = base_kwargs.get('n_conv_per_stage', [2] * n_stages)
        n_conv_per_stage_decoder = base_kwargs.get('n_conv_per_stage_decoder', [2] * (n_stages - 1))

        config['architecture'] = {
            'network_class_name': 'nnunetv2.octree_extensions.networks.learnable_octree_unet.LearnableOctreeUNet',
            'arch_kwargs': {
                'n_stages': n_stages,
                'features_per_stage': features_per_stage,
                'strides': strides,
                'kernel_sizes': kernel_sizes,
                'n_conv_per_stage': n_conv_per_stage,
                'num_conv_per_stage_decoder': n_conv_per_stage_decoder,
                'deep_supervision': True,
                'sparse_lr_ratio': 2.0,
                'initial_lr': 0.5e-2,
            },
            '_kw_requires_import': base_arch.get('_kw_requires_import', []),
        }

        config['preprocessor'] = 'nnunetv2.preprocessing.preprocessors.default_preprocessor.DefaultPreprocessor'

        for key in ['conv_op', 'norm_op', 'dropout_op', 'nonlin', 'nonlin_first']:
            if key in base_kwargs:
                config['architecture']['arch_kwargs'][key] = base_kwargs[key]

        config['description'] = 'OcTreeMamba_Enc'
        return config
