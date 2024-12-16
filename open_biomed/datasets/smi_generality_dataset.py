import logging
logger = logging.getLogger(__name__)

from abc import ABC, abstractmethod

import os
import csv

import torch
from torch.utils.data import Dataset

from feature.mol_featurizer import MolMultiModalFeaturizer
from feature.text_featurizer import TextTransformerTokFeaturizer
from utils.mol_utils import valid_smiles

import pdb

class CapEditDataset(Dataset, ABC):
    def __init__(self, path, config):
        super(CapEditDataset, self).__init__()
        self.path = path
        self.config = config
        self._load_data()
        self._featurize()

    @abstractmethod
    def _load_data(self):
        raise NotImplementedError

    def _featurize(self):
        """
        derive each item representation
        1. aggregate all the featurizers
        2. derive each item representation
        """

    def __getitem__(self, index):
        return self.mols[index]

    def __len__(self):
        return len(self.smiles)

class CheBI_20(MolCapDataset):
    def __init__(self, path, config, split):
        self.split = split
        super(CheBI_20, self).__init__(path, config)

    def _load_data(self):
        # get several list of SMILES and text



SUPPORTED_CAPEDIT_DATASET = {
    "chebi-20": CheBI_20_Edit
}