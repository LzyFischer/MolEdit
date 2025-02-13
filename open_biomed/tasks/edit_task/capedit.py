import logging
logger = logging.getLogger(__name__)

import pdb
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import json
from tqdm import tqdm
import numpy as np
import yaml
import wandb

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import BertTokenizerFast
from models.task_model.molcap_model import MolCapModel, GraphEnhancedMolCapModel

from nltk.translate.bleu_score import corpus_bleu
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from copy import deepcopy


from easyeditor.trainer.losses import kl_loc_loss
from easyeditor.dataset.capedit_dataset import SUPPORTED_CAPEDIT_DATASET
from models.multimodal.text2mol import Text2MolMLP
from easyeditor.trainer.capedit_trainer import CapEditTrainer
from easyeditor.trainer.capedit_trainer_moledit import CapEditTrainerMolEdit
from tasks.edit_task.util_edit import train_molcap

from utils import AverageMeter, ToDevice, MolCollator


# from easyeditor.trainer.training_hparams import MENDRMultimodalTrainingHparams
from easyeditor.trainer.training_hparams import MENDMultimodalTrainingHparams
from easyeditor.trainer.training_hparams import SERACMultimodalTrainingHparams
from easyeditor.trainer.training_hparams import FTHyperParams
from easyeditor.trainer.training_hparams import MolEditTrainingHparams

EDIT_HPARAMS_DICT = {
    'MEND': MENDMultimodalTrainingHparams,
    'SERAC': SERACMultimodalTrainingHparams,
    'FT': FTHyperParams,
    'MolEdit': MolEditTrainingHparams
}

def add_arguments(parser):
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--config_path", type=str, default="")
    parser.add_argument('--dataset', type=str, default='reliability')
    parser.add_argument("--loc_dataset", type=str, default='locality')
    parser.add_argument("--dataset_path", type=str, default='./datasets/moledit/chebi-20')
    parser.add_argument("--output_path", type=str, default="./ckpts/edit_ckpts/caption.pth")
    parser.add_argument("--caption_save_path", type=str, default="../assets/capedit/outputs.txt")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "eval"])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--val_batch_size", type=int, default=2)
    parser.add_argument("--logging_steps", type=int, default=300)
    parser.add_argument("--text2mol_bert_path", type=str, default="./ckpts/text_ckpts/scibert_scivocab_uncased/")
    parser.add_argument("--text2mol_data_path", type=str, default="./assets/molcap/text2mol/")
    parser.add_argument("--text2mol_ckpt_path", type=str, default="./ckpts/fusion_ckpts/text2mol/test_outputfinal_weights.320.pt")
    parser.add_argument("--wandb", type=str, default='False', choices=['True', 'False'])
    parser.add_argument("--edit_module", type=str, default='all', choices=['all', 'encoder', 'decoder'])
    parser.add_argument("--train_log_output", type=str, default='False', choices=['True', 'False'])
    parser.add_argument("--cedit", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--loc", type=str, default="False", choices=["True", "False"])
    parser.add_argument("--expertise", type=str, default="all", choices=["type", "function", "origin", "property", "structure", "all"])
    parser.add_argument("--moe_lora", type=str, default="True", choices=["True", "False"])
    parser.add_argument("--switch_type", type=str, default="Origin", choices=['Origin', "No", "Expertise"])

if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )

    
    # load config
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args()
    # str2bool
    args.wandb = True if args.wandb == 'True' else False
    args.loc = True if args.loc == 'True' else False
    args.moe_lora = True if args.moe_lora == 'True' else False
    args.train_log_output = True if args.train_log_output == 'True' else False

    device = torch.device(args.device)
    # set random seed
    if args.seed is not None:
        torch.manual_seed(args.seed)

    config = json.load(open(args.config_path))

    # load dataset
    """Here we load dataset from knowledge editing task, only train and test datasets are used"""
    edit_model_name = config['edit_config_path'].split('/')[1]

    training_hparams = EDIT_HPARAMS_DICT[edit_model_name].from_hparams(config['edit_config_path'], config, args)

    if args.expertise == "all":
        train_dataset = SUPPORTED_CAPEDIT_DATASET[args.dataset](os.path.join(args.dataset_path, 'train.json'), None, training_hparams)
        eval_dataset = SUPPORTED_CAPEDIT_DATASET[args.dataset](os.path.join(args.dataset_path, 'test.json'), None, training_hparams)
    else:
        train_dataset = SUPPORTED_CAPEDIT_DATASET[args.dataset](os.path.join(args.dataset_path, f'train_{args.expertise}.json'), None, training_hparams)
        eval_dataset = SUPPORTED_CAPEDIT_DATASET[args.dataset](os.path.join(args.dataset_path, f'test_{args.expertise}.json'), None, training_hparams)
    # load model and knowledge editing model
    """load the model and load the pretrained weights"""
    
    if 'ft' in edit_model_name.lower() or 'moledit' in edit_model_name.lower():
        if hasattr(args, 'wandb') and args.wandb:
            wandb.init(project="moledit", config=training_hparams)
            wandb.run.name = training_hparams.model_name
        else:
            wandb.init(mode='disabled')
        
        # initialize model
        config['network']['text']['moe_lora'] = args.moe_lora
        config['network']['graph']['moe_lora'] = args.moe_lora
        if config["data"]["mol"]["featurizer"]["structure"]["name"] == "MultiScale":
            model = GraphEnhancedMolCapModel(config["network"], all_config=config)
        else:
            model = MolCapModel(config["network"], all_config=config)
        model = model.to(device)

        # load state_dict
        if 'molfm' in args.config_path:
            state_dict = torch.load('./ckpts/finetune_ckpts/molcap/molfm/checkpoint.pth', map_location=device)["model_state_dict"]
            res = model.load_state_dict(state_dict, strict=False)
            misskeys = [k for k in res.missing_keys if 'lora' not in k]
            assert len(misskeys) == 0
        # else:
        #     state_dict = torch.load(args.output_path, map_location=device)["model_state_dict"]
        #     res = model.load_state_dict(state_dict, strict=False)
        #     misskeys = [k for k in res.missing_keys if 'edit' not in k]
        #     unexpkeys = [k for k in res.unexpected_keys if 'edit' not in k]
        #     print(f"missing keys: {misskeys}")
        #     print(f"unexpected keys: {unexpkeys}")

        
        # loader data
        train_loader = DataLoader(train_dataset, batch_size=training_hparams.batch_size,
                                       shuffle=True, collate_fn=train_dataset.collate_fn)
        val_loader = DataLoader(eval_dataset, batch_size=training_hparams.batch_size,
                                       shuffle=False, collate_fn=eval_dataset.collate_fn)

        
        if 'ft' in edit_model_name.lower():
            train_molcap(val_loader, model, training_hparams, args.device)
        else:
            trainer = CapEditTrainerMolEdit(
                config=training_hparams,
                train_set=train_dataset,
                val_set=eval_dataset
            )

            trainer.run()
    else:
        if args.mode == "train":        
            trainer = CapEditTrainer(
                config=training_hparams,
                train_set=train_dataset,
                val_set=eval_dataset
            )

            trainer.run()
        else:
            # evalulate the knowlege editing model with val
            trainer = CapEditTrainer(
                config=training_hparams,
                train_set=eval_dataset,
                val_set=eval_dataset
            )

            trainer.run()