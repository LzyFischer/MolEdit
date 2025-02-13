from dataclasses import dataclass
from typing import Optional, Any, List
import yaml

from util.hparams import HyperParams


@dataclass
class FTHyperParams(HyperParams):
    # Method
    layers: List[int]
    num_steps: int
    lr: float
    weight_decay: float
    kl_factor: float
    norm_constraint: float
    log_interval: int

    # Module templates
    rewrite_module_tmp: str
    layer_module_tmp: str
    mlp_module_tmp: str
    attn_module_tmp: str
    ln_f_module: str
    lm_head_module: str
    device: int
    alg_name: str
    model_name: str
    objective_optimization: str

    # Defaults
    batch_size: int = 64
    val_batch_size: int = 64
    max_length: int = 40
    model_parallel: bool = False

    cfg: Any = None
    args: Any = None
    max_epochs: int = 100

    cedit: float = 0.1
    cloc: float = 1.0

    loc: str = None

    @classmethod
    def from_hparams(cls, hparams_name_or_path: str, cfg=None, args=None):

        if '.yaml' not in hparams_name_or_path:
            hparams_name_or_path = hparams_name_or_path + '.yaml'

        with open(hparams_name_or_path, "r") as stream:
            config = yaml.safe_load(stream)
            config = super().construct_float_from_scientific_notation(config)

        assert (config and config['alg_name'] == 'FT') or print(f'FTHyperParams can not load from {hparams_name_or_path}, '
                                                f'alg_name is {config["alg_name"]} ')

        if cfg is not None and args is not None:
            # add 
            config['args'] = args
            config['cfg'] = cfg
            # replace
            config['max_epochs'] = args.epochs
            config['batch_size'] = args.batch_size
            config['val_batch_size'] = args.batch_size
            config['lr'] = args.lr
            config['device'] = int(config['args'].device.split(":")[-1])
            config['cedit'] = config['args'].cedit
            
        return cls(**config)
