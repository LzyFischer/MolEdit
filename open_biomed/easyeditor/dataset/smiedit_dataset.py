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
sys.path.append("./open_biomed/easyeditor")

from trainer.utils import dict_to
import random
import transformers

# add path to sys.path
import sys
sys.path.append("./open_biomed")

from feature.mol_featurizer_edit import MolMultiModalFeaturizerEdit
from feature.text_featurizer_edit import TextTransformerTokFeaturizerEdit
from utils.mol_utils import valid_smiles
from torch_geometric.data import Data, Batch

import pdb


class CheBI_20_SmiEdit(Dataset, ABC):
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
        self.featurizer = featurizer
        for i, record in enumerate(tqdm(self.annotation)):
            if not valid_smiles(record['SMILES']) or not valid_smiles(record['locality']['SMILES']):
                continue
            
            try: # outputs -> w2c
                mol = featurizer(record['outputs'], skip=['text'])
            except:
                mol = featurizer(record['SMILES'], skip=['text'])

            try: # corrupted -> c2w
                mol_target = featurizer(record['corrupted_SMILES'], skip=['text'])
            except:
                mol_target = featurizer(record['SMILES'], skip=['text'])

            try: # for text2smi the des is not separated
                description = ''.join(record['description'].keys())
            except:
                description = ''.join(record['description'])
            text = featurizer(description, skip=['structure'])
            seg_ids = self.get_segment_ids(record['description'], text['text']['input_ids'])
            
            
            loc_mol = featurizer(record['locality']['SMILES'], skip=['text'])
            des_loc = ''.join(record['locality']['description'].keys())
            loc_text = featurizer(des_loc, skip=['structure'])
            loc_seg_ids = self.get_segment_ids(record['locality']['description'].keys(), loc_text['text']['input_ids'])
            
            try: # c2w
                des_rpr = ''.join([list(expertise.keys())[0] for expertise in record['rephrased_description']])
            except:
                des_rpr = ''.join(record['rephrased_description'])
            rpr_text = featurizer(des_rpr, skip=['structure'])
            rpr_seg_ids = self.get_segment_ids(record['rephrased_description'], rpr_text['text']['input_ids'])

            text = {
                'text': 
                {
                    'input_ids': torch.tensor(text['text']['input_ids']),
                    'attention_mask': torch.tensor(text['text']['attention_mask']),
                    'seg_ids': torch.tensor(seg_ids),
                }
            }
            mol = {
                'structure': {
                    'input_ids': torch.tensor(mol['structure']['input_ids']),
                    'attention_mask': torch.tensor(mol['structure']['attention_mask'])
                }
            }
            mol_target = {
                'structure': {
                    'input_ids': torch.tensor(mol_target['structure']['input_ids']),
                    'attention_mask': torch.tensor(mol_target['structure']['attention_mask'])
                }
            }
            loc_mol = {
                'structure': {
                    'input_ids': torch.tensor(loc_mol['structure']['input_ids']),
                    'attention_mask': torch.tensor(loc_mol['structure']['attention_mask'])
                }
            }
            loc_text = {
                'text': 
                {
                    'input_ids': torch.tensor(loc_text['text']['input_ids']),
                    'attention_mask': torch.tensor(loc_text['text']['attention_mask']),
                    'seg_ids': torch.tensor(loc_seg_ids),
                }
            }
            rpr_text = {
                'text':
                {
                    'input_ids': torch.tensor(rpr_text['text']['input_ids']),
                    'attention_mask': torch.tensor(rpr_text['text']['attention_mask']),
                    'seg_ids': torch.tensor(rpr_seg_ids),
                }
            }

            # define item
            item = {
                'text': text,
                'mol_target': mol_target,
                'loc_mol': loc_mol,
                'loc_text': loc_text,
                'origin_mol': mol,
                'rpr_text': rpr_text
            }
            # molecule, rephrase_smile, locality_smile

            data.append(item)
        self._data = data
        print(f"Loaded data size: {len(self._data)}")

    def get_segment_ids(self, inputs, input_ids):
        input_ids = torch.tensor(input_ids)
        segmentation_ids = torch.zeros_like(input_ids)
        current_idx = 0
        segment_id = 0

        tokenizer = self.featurizer.featurizers['text'].tokenizer
        for segment in inputs:
            segment_tokens = tokenizer(segment, truncation=True, return_tensors="pt")["input_ids"].squeeze(0)[1:-1]  # Remove [CLS] and [SEP]
            seg_len = len(segment_tokens)
            segmentation_ids[current_idx:current_idx + seg_len] = segment_id  # Assign segment ID
            current_idx += seg_len
            segment_id += 1 
        
        return segmentation_ids


    def __getitem__(self, index):
        return self._data[index]
    
    def __len__(self):
        return len(self._data)

    def collate_fn(self, batch):
        # self._build(self.config)

        # smiles as the target for smiedit task
        smiles_ids = [item['mol_target']['structure']['input_ids'] for item in batch]
        smiles_ids = pad_sequence(smiles_ids, batch_first=True, padding_value=0)
        smiles_mask = [item['mol_target']['structure']['attention_mask'] for item in batch]
        smiles_mask = pad_sequence(smiles_mask, batch_first=True, padding_value=0)

        text_ids = [item['text']['text']['input_ids'] for item in batch]
        text_ids = pad_sequence(text_ids, batch_first=True, padding_value=0)
        text_mask = [item['text']['text']['attention_mask'] for item in batch]
        text_mask = pad_sequence(text_mask, batch_first=True, padding_value=0)
        seg_ids = [item['text']['text']['seg_ids'] for item in batch]
        seg_ids = pad_sequence(seg_ids, batch_first=True, padding_value=-1)
        
        loc_smiles_ids = [item['loc_mol']['structure']['input_ids'] for item in batch]
        loc_smiles_ids = pad_sequence(loc_smiles_ids, batch_first=True, padding_value=0)
        loc_smiles_mask = [item['loc_mol']['structure']['attention_mask'] for item in batch]
        loc_smiles_mask = pad_sequence(loc_smiles_mask, batch_first=True, padding_value=0)
        loc_text_ids = [item['loc_text']['text']['input_ids'] for item in batch]
        loc_text_ids = pad_sequence(loc_text_ids, batch_first=True, padding_value=0)
        loc_text_mask = [item['loc_text']['text']['attention_mask'] for item in batch]
        loc_text_mask = pad_sequence(loc_text_mask, batch_first=True, padding_value=0)
        loc_seg_ids = [item['loc_text']['text']['seg_ids'] for item in batch]
        loc_seg_ids = pad_sequence(loc_seg_ids, batch_first=True, padding_value=-1)


        origin_smiles_ids = [item['origin_mol']['structure']['input_ids'] for item in batch]
        origin_smiles_ids = pad_sequence(origin_smiles_ids, batch_first=True, padding_value=0)
        origin_smiles_mask = [item['origin_mol']['structure']['attention_mask'] for item in batch]
        origin_smiles_mask = pad_sequence(origin_smiles_mask, batch_first=True, padding_value=0)
        rpr_text_ids = [item['rpr_text']['text']['input_ids'] for item in batch]
        rpr_text_ids = pad_sequence(rpr_text_ids, batch_first=True, padding_value=0)
        rpr_text_mask = [item['rpr_text']['text']['attention_mask'] for item in batch]
        rpr_text_mask = pad_sequence(rpr_text_mask, batch_first=True, padding_value=0)
        rpr_seg_ids = [item['rpr_text']['text']['seg_ids'] for item in batch]
        rpr_seg_ids = pad_sequence(rpr_seg_ids, batch_first=True, padding_value=-1)


        # edit_inner
        edit_inner = {"structure": {'input_ids': smiles_ids, 'attention_mask': smiles_mask},
        'text': {'input_ids': text_ids, 'attention_mask': text_mask, 'seg_ids': seg_ids}}


        # edit_inner['graph'] = Batch.from_data_list(graph)
        # edit_inner['labels_ids'] = text_ids
        # edit_inner['labels_mask'] = text_mask
        # edit_inner['smiles_ids'] = smiles_ids
        # edit_inner['smiles_mask'] = smiles_mask
        
        # loc
        loc = {"structure": {'input_ids': loc_smiles_ids, 'attention_mask': loc_smiles_mask}, 
        "text": {'input_ids': loc_text_ids, 'attention_mask': loc_text_mask, 'seg_ids': loc_seg_ids}}

        rpr = {"structure": {'input_ids': origin_smiles_ids, 'attention_mask': origin_smiles_mask}, 
        "text": {'input_ids': rpr_text_ids, 'attention_mask': rpr_text_mask, 'seg_ids': rpr_seg_ids}}
        
        batch = {
            "edit_inner": edit_inner,
            "loc": loc,
            'rpr': rpr
        }

        return dict_to(batch, self.config.args.device)



SUPPORTED_SMIEDIT_DATASET = {
    "chebi-20": CheBI_20_SmiEdit,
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