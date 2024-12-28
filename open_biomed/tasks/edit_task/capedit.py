import logging
logger = logging.getLogger(__name__)

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import json
from tqdm import tqdm
import numpy as np
import yaml

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import BertTokenizerFast

from nltk.translate.bleu_score import corpus_bleu
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer



from easyeditor.dataset.capedit_dataset import SUPPORTED_CAPEDIT_DATASET
from models.multimodal.text2mol import Text2MolMLP
from models.edit.multimodal_trainer import MultimodalTrainer

from utils import AverageMeter, ToDevice, MolCollator

import pdb

from easyeditor.trainer.training_hparams import MENDRMultimodalTrainingHparams
from easyeditor.trainer.training_hparams import MENDMultimodalTrainingHparams
from easyeditor.trainer.training_hparams import SERACMultimodalTrainingHparams

EDIT_HPARAMS_DICT = {
    'MEND': MENDMultimodalTrainingHparams,
    'MENDR': MENDRMultimodalTrainingHparams,
    'SERAC': SERACMultimodalTrainingHparams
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
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--logging_steps", type=int, default=300)
    parser.add_argument("--text2mol_bert_path", type=str, default="./ckpts/text_ckpts/scibert_scivocab_uncased/")
    parser.add_argument("--text2mol_data_path", type=str, default="./assets/molcap/text2mol/")
    parser.add_argument("--text2mol_ckpt_path", type=str, default="./ckpts/fusion_ckpts/text2mol/test_outputfinal_weights.320.pt")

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
    device = torch.device(args.device)

    config = json.load(open(args.config_path))
    # edit config
    # edit_config = yaml.load(open(config["edit_config_path"], "r"), Loader=yaml.FullLoader)
    # merge
    # hparams = {**config, **edit_config}

    # load dataset
    """Here we load dataset from knowledge editing task, only train and test datasets are used"""
    edit_model_name = config['edit_config_path'].split('/')[1]

    training_hparams = EDIT_HPARAMS_DICT[edit_model_name].from_hparams(config['edit_config_path'], config, args)
    train_dataset = SUPPORTED_CAPEDIT_DATASET[args.dataset](os.path.join(args.dataset_path, 'train.json'), None, training_hparams)
    eval_dataset = SUPPORTED_CAPEDIT_DATASET[args.dataset](os.path.join(args.dataset_path, 'test.json'), None, training_hparams)
    # load model and knowledge editing model
    """load the model and load the pretrained weights"""
    
    if args.mode == "train":        
        trainer = MultimodalTrainer(
            config=training_hparams,
            train_set=train_dataset,
            val_set=eval_dataset
        )

        trainer.run()
    else:
        # evalulate the knowlege editing model with val
        trainer = MultimodalTrainer(
            config=training_hparams,
            train_set=eval_dataset,
            val_set=eval_dataset
        )

        trainer.run()