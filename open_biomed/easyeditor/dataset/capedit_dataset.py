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
from rdkit import Chem
from rdkit.Chem import rdmolops
from rdkit.Chem import BRICS

import pdb

def brics_decompose_with_indices(mol):
    """
    Decomposes a molecule using BRICS and maps the fragments back to atom indices.

    Args:
        mol: RDKit Mol object of the molecule.

    Returns:
        List of tuples, where each tuple contains the fragment SMILES and its atom indices in the original molecule.
    """
    if not mol:
        raise ValueError("Invalid molecule input.")

    for a in mol.GetAtoms():
        a.SetIntProp("__origIdx", a.GetIdx())

    fragmented = BRICS.BreakBRICSBonds(mol)
    pieces = Chem.GetMolFrags(fragmented, asMols=True)
    pieces_idx = []
    for i in range(len(pieces)):
        piece_idx = []
        for a in pieces[i].GetAtoms():
            try:
                piece_idx.append(a.GetIntProp("__origIdx"))
            except:
                continue
        pieces_idx.append(piece_idx)
    
    return pieces_idx



    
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
            if not valid_smiles(record['SMILES']) or not valid_smiles(record['locality']['SMILES']):
                continue
            # derive graph representation
            mol = featurizer(record['SMILES'], skip=['text'])
            seg_ids = self.get_segment_ids(record['SMILES'])
            # build description
            # description = ''.join(record['description'].keys())
            # text_pred = featurizer(description, skip=['structure'])
            try: # if succeed, correct2wrong
                description_target = ''.join(record['corrupted_description'].keys())
            except:
                description_target = ''.join(record['description'].keys())
            text_target = featurizer(description_target, skip=['structure'])
            loc_mol = featurizer(record['locality']['SMILES'], skip=['text'])
            loc_seg_ids = self.get_segment_ids(record['locality']['SMILES'])
            des_loc = ''.join(record['locality']['description'].keys()) # training dataset default learned by models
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
                        },
                        'seg_ids': torch.tensor(seg_ids)
                 }
            }
            loc_mol = {
                'structure':
                {
                    'graph': loc_mol['structure']['graph'],
                    'SMILES': {
                        'input_ids': torch.tensor(loc_mol['structure']['SMILES']['input_ids']),
                        'attention_mask': torch.tensor(loc_mol['structure']['SMILES']['attention_mask'])
                    },
                    'seg_ids': torch.tensor(loc_seg_ids)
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
        print(f"Dataset size: {len(self._data)}")
        

    def get_segment_ids(self, smiles):
        mol = Chem.MolFromSmiles(smiles)

        # Get fragments (as tuples of atom indices)
        # frags = Chem.GetMolFrags(mol, asMols=False, sanitizeFrags=True)
        frags = brics_decompose_with_indices(mol)

        # Create a tensor to represent segmentation IDs
        num_atoms = mol.GetNumAtoms()
        segmentation_ids = torch.zeros(num_atoms, dtype=torch.long)  # One segment ID per atom

        # Assign segment IDs based on subgraph atom indices
        for segment_id, frag in enumerate(frags):
            for atom_idx in frag:
                segmentation_ids[atom_idx] = segment_id
        
        return segmentation_ids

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
        seg_ids = [item['graph']['structure']['seg_ids'] for item in batch]
        seg_ids = pad_sequence(seg_ids, batch_first=True, padding_value=-1)
        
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
        loc_seg_ids = [item['loc_mol']['structure']['seg_ids'] for item in batch]
        loc_seg_ids = pad_sequence(loc_seg_ids, batch_first=True, padding_value=-1)
        # edit_inner
        edit_inner = {"structure": {'SMILES': {'input_ids': smiles_ids, 'attention_mask': smiles_mask}, 'graph': graph, 'seg_ids': seg_ids},
        'text': {'input_ids': text_ids, 'attention_mask': text_mask}}

        # edit_inner['graph'] = Batch.from_data_list(graph)
        # edit_inner['labels_ids'] = text_ids
        # edit_inner['labels_mask'] = text_mask
        # edit_inner['smiles_ids'] = smiles_ids
        # edit_inner['smiles_mask'] = smiles_mask

        # loc
        loc = {"structure": {'SMILES': {'input_ids': loc_smiles_ids, 'attention_mask': loc_smiles_mask}, 'graph': loc_graph, 'seg_ids': loc_seg_ids}, 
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