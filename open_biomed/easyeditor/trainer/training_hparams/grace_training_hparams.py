from dataclasses import dataclass
import sys 
sys.path.append("./open_biomed/easyeditor")
from util.hparams import HyperParams
from typing import Optional, Any, List
import yaml


@dataclass
class GRACETrainingHparams(HyperParams):
    
    # Model
    name: str
    model_name: str
    model_class: str
    tokenizer_class: str
    tokenizer_name: str
    inner_params: List[str]

    archive: Any

    # Method
    alg_name: str
    alg: str
    lr: float
    lr_scale: float
    edit_lr: float
    lr_lr: float
    seed: int
    debug: bool
    cedit: float
    iedit: float
    cloc: float
    cbase: float
    dropout: float
    train_base: bool
    no_grad_layers: Any
    one_sided: bool
    n_hidden: int
    hidden_dim: Any
    init: str
    norm: bool
    combine: bool
    x_only: bool
    delta_only: bool
    act: str
    rank: int
    mlp_class: str

    eps: float
    dist_fn: str
    replacement: str
    num_pert: int
    val_init: str
    val_train: str
    val_reg: str
    n_iter: int
    eps_expand: str


    shared: bool

    # Output

    results_dir: str

    # Train
    device: str
    batch_size: int
    model_save_pt: int
    silent: bool
    log_interval: int
    eval_log_interval:int
    final_eval:bool
    val_interval: int
    early_stop_patience: int
    early_stop_key: str
    eval_only: bool
    half: bool
    save: bool
    verbose: bool

    val_batch_size: int
    accumulate_bs: int
    val_steps: int
    opt: str
    grad_clip: float

    exact_match: bool = False
    model_parallel: bool = False
    freeze_qformer: bool = True
    max_epochs: Optional[int] = None
    max_iters: Optional[int] = None  
    pretrained_ckpt: Optional[str] = None

    cfg: Any = None
    args: Any = None
    
    @classmethod
    def from_hparams(cls, hparams_name_or_path: str, cfg: Any, args: Any):

        if '.yaml' not in hparams_name_or_path:
            hparams_name_or_path = hparams_name_or_path + '.yaml'

        with open(hparams_name_or_path, "r") as stream:
            config = yaml.safe_load(stream)
            config = super().construct_float_from_scientific_notation(config)

        assert (config and config['alg'] == 'GRACE') or print(f'MolEditTrainingHparams can not load from {hparams_name_or_path}, '
                                                f'alg_name is {config["alg"]} ')
        # add 
        config['args'] = args
        config['cfg'] = cfg
        # replace
        config['max_epochs'] = args.epochs
        config['device'] = int(config['args'].device.split(":")[-1])
        config['batch_size'] = args.batch_size
        config['val_batch_size'] = args.val_batch_size
        config['lr'] = args.lr
        
        return cls(**config)
    