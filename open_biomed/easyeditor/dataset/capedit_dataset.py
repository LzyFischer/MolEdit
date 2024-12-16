import logging
logger = logging.getLogger(__name__)

from abc import ABC, abstractmethod
import json
import typing

import os
import csv
from tqdm import tqdm

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch

from collections import OrderedDict
from torch.nn.utils.rnn import pad_sequence

import sys
sys.path.append("/project/uvadm/zhenyu/project/OpenBioMed/open_biomed/easyeditor")

from trainer.utils import dict_to
import random
import transformers

# add path to sys.path
import sys
sys.path.append("/project/uvadm/zhenyu/project/OpenBioMed/open_biomed")

from feature.mol_featurizer_edit import MolMultiModalFeaturizerEdit
from feature.text_featurizer_edit import TextTransformerTokFeaturizerEdit
from utils.mol_utils import valid_smiles
from torch_geometric.data import Data, Batch

import pdb

# class CheBI_20_CapEdit(Dataset, ABC):
#     def __init__(self, path, config, split):
#         self.split = split
#         super(CheBI_20_CapEdit, self).__init__(path, config)
#         self.path = path
#         self.config = config
#         self._load_data()
#         self._featurize()
    
#     def _featurize(self):
#         """
#         derive each item representation
#         1. aggregate all the featurizers
#         2. derive each item representation
#         """
#         featurizer = MolMultiModalFeaturizer(self.config)
#         featurizer.set_mol2text_dict(self.smi2text)
#         self.mols = [featurizer(smi) for smi in self.smiles]
        

#     def __getitem__(self, index):
#         return self.mols[index]

#     def __len__(self):
#         return len(self.smiles)

#     def _load_data(self):
#         self.smiles = []
#         self.texts = []
#         with open(os.path.join(self.path, self.split + ".txt")) as f:
#             reader = csv.DictReader(f, delimiter='\t', quoting=csv.QUOTE_NONE)
#             for line in reader:
#                 if valid_smiles(line["SMILES"]):
#                     self.smiles.append(line["SMILES"])
#                     self.texts.append(line["text"])
#         self.smi2text = dict(zip(self.smiles, self.texts))
#         if "additional_text" in self.config["modality"]:
#             self.smi2addtext = dict(zip(self.smiles, self.texts))




    
class CheBI_20_CapEdit(Dataset, ABC):
    def __init__(self, path: str, size:  typing.Optional[int] = None, config=None, *args, **kwargs):
        """
        """

        # tokenizer
        super().__init__()
        self.config = config
        self.path = path

        # load data
        self.annotation = json.load(open(path, "r"))

        data = []
        if size is not None:
            self.annotation = self.annotation[:size]  
        featurizer = MolMultiModalFeaturizerEdit(self.config)
        for i, record in enumerate(tqdm(self.annotation)):
            # derive graph representation
            mol = featurizer(record['SMILES'], skip=['text'])
            # build description
            # description = ''.join(record['description'].keys())
            # text_pred = featurizer(description, skip=['structure'])
            description_target = ''.join(record['corrupted_description'].keys())
            text_target = featurizer(description_target, skip=['structure'])
            loc_mol = featurizer(record['locality']['SMILES'], skip=['text'])
            des_loc = ''.join(record['locality']['description'].keys())
            loc_text = featurizer(des_loc, skip=['structure'])
            # tensor
            text_target = {
                'text': 
                {
                    'input_ids': torch.tensor(text_target['text']['input_ids']),
                    'attention_mask': torch.tensor(text_target['text']['attention_mask'])
                }
            }
            mol = {
                'structure':
                 {
                        'graph': mol['structure']['graph'],
                        'SMILES': {
                            'input_ids': torch.tensor(mol['structure']['SMILES']['input_ids']),
                            'attention_mask': torch.tensor(mol['structure']['SMILES']['attention_mask'])
                        }
                 }
            }
            loc_mol = {
                'structure':
                {
                    'graph': loc_mol['structure']['graph'],
                    'SMILES': {
                        'input_ids': torch.tensor(loc_mol['structure']['SMILES']['input_ids']),
                        'attention_mask': torch.tensor(loc_mol['structure']['SMILES']['attention_mask'])
                    }
            }
            }
            loc_text = {
                'text': 
                {
                    'input_ids': torch.tensor(loc_text['text']['input_ids']),
                    'attention_mask': torch.tensor(loc_text['text']['attention_mask'])
                }
            }

            # featurizer.set_mol2text_dict(self.smi2text)
            """
            'graph', 'text_pred':{'input_ids', 'attention_mask'}, 'text_target':{'input_ids', 'attention_mask'},}
            """
            item = {
                'graph': mol,
                # 'text_pred': text_pred,
                'text_target': text_target,
                'loc_mol': loc_mol,
                'loc_text': loc_text
            }
            # molecule, rephrase_smile, locality_smile

            data.append(item)
        self._data = data

    def __getitem__(self, index):
        return self._data[index]
    
    def __len__(self):
        return len(self._data)

    # def _build(self, config):
    #     if not isinstance(config, dict):
    #         return
    #     if "model_name_or_path" in config:
    #         tokenizer = name2tokenizer[config["transformer_type"]].from_pretrained(config["model_name_or_path"])
    #         if config["transformer_type"] == "gpt2":
    #             tokenizer.pad_token = tokenizer.eos_token
    #         config["collator"] = DataCollatorWithPadding(
    #             tokenizer=tokenizer,
    #             padding=True
    #         )
    #         return
    #     for key in config:
    #         self._build(config[key])
    
    # def _collate_single(self, data, config):
    #     if isinstance(data[0], Data):
    #         return Batch.from_data_list(data)
    #     elif torch.is_tensor(data[0]):
    #         return torch.stack([x.squeeze() for x in data])
    #     elif isinstance(data[0], BatchEncoding):
    #         return config["collator"](data)
    #     elif isinstance(data[0], dict):
    #         result = {}
    #         for key in data[0]:
    #             result[key] = self._collate_single([x[key] for x in data], config[key] if key in config else {})
    #         return result
    #     elif isinstance(data[0], int):
    #         return torch.tensor(data).view((-1, 1))


    def collate_fn(self, batch):
        # self._build(self.config)
        # self.tokenizer = T5Tokenizer.from_pretrained('laituan245/molt5-base-smiles2caption', model_max_length=512)
        graph = [item['graph']['structure']['graph'] for item in batch]
        graph = Batch.from_data_list(graph).to(self.config.args.device)
        smiles_ids = [item['graph']['structure']['SMILES']['input_ids'] for item in batch]
        # # pdb.set_trace()
        smiles_ids = pad_sequence(smiles_ids, batch_first=True, padding_value=0)
        smiles_mask = [item['graph']['structure']['SMILES']['attention_mask'] for item in batch]
        smiles_mask = pad_sequence(smiles_mask, batch_first=True, padding_value=0)
        text_ids = [item['text_target']['text']['input_ids'] for item in batch]
        text_ids = pad_sequence(text_ids, batch_first=True, padding_value=0)
        text_mask = [item['text_target']['text']['attention_mask'] for item in batch]
        text_mask = pad_sequence(text_mask, batch_first=True, padding_value=0)
        
        loc_graph = [item['loc_mol']['structure']['graph'] for item in batch]
        loc_graph = Batch.from_data_list(loc_graph).to(self.config.args.device)
        loc_smiles_ids = [item['loc_mol']['structure']['SMILES']['input_ids'] for item in batch]
        loc_smiles_ids = pad_sequence(loc_smiles_ids, batch_first=True, padding_value=0)
        loc_smiles_mask = [item['loc_mol']['structure']['SMILES']['attention_mask'] for item in batch]
        loc_smiles_mask = pad_sequence(loc_smiles_mask, batch_first=True, padding_value=0)
        loc_text_ids = [item['loc_text']['text']['input_ids'] for item in batch]
        loc_text_ids = pad_sequence(loc_text_ids, batch_first=True, padding_value=0)
        loc_text_mask = [item['loc_text']['text']['attention_mask'] for item in batch]
        loc_text_mask = pad_sequence(loc_text_mask, batch_first=True, padding_value=0)

        # edit_inner
        edit_inner = {"structure": {'SMILES': {'input_ids': smiles_ids, 'attention_mask': smiles_mask}, 'graph': graph},
        'text': {'input_ids': text_ids, 'attention_mask': text_mask}}

        # edit_inner['graph'] = Batch.from_data_list(graph)
        # edit_inner['labels_ids'] = text_ids
        # edit_inner['labels_mask'] = text_mask
        # edit_inner['smiles_ids'] = smiles_ids
        # edit_inner['smiles_mask'] = smiles_mask


        
        # loc
        loc = {"structure": {'SMILES': {'input_ids': loc_smiles_ids, 'attention_mask': loc_smiles_mask}, 'graph': loc_graph}, 
        "text": {'input_ids': loc_text_ids, 'attention_mask': loc_text_mask}}
        
        
        batch = {
            "edit_inner": edit_inner,
            "loc": loc
        }

        return dict_to(batch, self.config.args.device)



SUPPORTED_CAPEDIT_DATASET = {
    "chebi-20": CheBI_20_CapEdit,
}


if __name__ == "__main__":
    # load config
    config = json.load(open("/project/uvadm/zhenyu/project/OpenBioMed/configs/capedit/momu-molt5.json", "r"))['data']['mol']
    dataset = CapEditDataset("/project/uvadm/zhenyu/project/OpenBioMed/datasets/moledit/locality_molecules.json", config=config, size=100)
    # use collate_fn
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=2, collate_fn=dataset.collate_fn)
    for batch in dataloader:
        print(batch)
        break