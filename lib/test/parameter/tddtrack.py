from lib.test.utils import TrackerParams
import os
from lib.test.evaluation.environment import env_settings
from lib.config.tddtrack.config import cfg, update_config_from_file


def parameters(yaml_name: str, epoch=None):
    params = TrackerParams()
    prj_dir = env_settings().prj_dir
    save_dir = env_settings().save_dir
    # update default config from yaml file
    yaml_file = os.path.join(prj_dir, 'experiments/tddtrack/%s.yaml' % yaml_name)
    update_config_from_file(yaml_file)
    params.cfg = cfg
    print("test config: ", cfg)

    # template and search region
    params.template_factor = cfg.TEST.TEMPLATE_FACTOR
    params.template_size = cfg.TEST.TEMPLATE_SIZE
    params.search_factor = cfg.TEST.SEARCH_FACTOR
    params.search_size = cfg.TEST.SEARCH_SIZE

    # Network checkpoint path
    epoch = cfg.TEST.EPOCH if epoch is None else epoch
    checkpoint_root = os.path.join(save_dir, 'checkpoints', 'train')
    params.checkpoint = os.path.join(checkpoint_root, 'tddtrack', yaml_name,
                                   f'TDDTrack_ep{epoch:04d}.pth.tar')
    # Existing experiments keep their original directory and checkpoint names.
    legacy_yaml_name = 'cadtrack' if yaml_name == 'tddtrack' else yaml_name
    candidates = [
        params.checkpoint,
        os.path.join(checkpoint_root, 'tddtrack', yaml_name, f'CADTrack_ep{epoch:04d}.pth.tar'),
        os.path.join(checkpoint_root, 'cadtrack', legacy_yaml_name, f'CADTrack_ep{epoch:04d}.pth.tar'),
    ]
    params.checkpoint = next((path for path in candidates if os.path.isfile(path)), params.checkpoint)
    # whether to save boxes from all queries
    params.save_all_boxes = False

    return params
