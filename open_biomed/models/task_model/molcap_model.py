import torch
import torch.nn as nn

from transformers.modeling_outputs import BaseModelOutput

from models.multimodal.molt5 import MolT5
from models import SUPPORTED_MOL_ENCODER
import pdb

from utils.mol_utils import convert_pyg_batch
from torch_geometric.utils import to_dense_batch

class MolCapModel(nn.Module):
    def __init__(self, config, all_config):
        super(MolCapModel, self).__init__()
        self.generate_model = MolT5(config["text"], all_config=all_config)
        if "structure" in config:
            self.encode_model = SUPPORTED_MOL_ENCODER[config["structure"]["name"]](**config["structure"], all_config=all_config)
            self.max_n_nodes = config["structure"]["max_n_nodes"]
        else:
            self.encode_model = None

    def forward(self, mol):
        labels = mol["text"]["input_ids"].masked_fill(~mol["text"]["attention_mask"].bool(), -100)
        h, encoder_attention_mask = self.encode(mol)
        return self.generate_model(
            encoder_outputs=h,
            encoder_attention_mask=encoder_attention_mask,
            decoder_attention_mask=mol["text"]["attention_mask"],
            labels=labels
        )

    def encode(self, mol):
        if self.encode_model is None:
            h = self.generate_model.encode(mol["structure"])
            encoder_attention_mask = mol["structure"]["attention_mask"]
        else:
            _, node_feats = self.encode_model(mol["structure"])
            h, encoder_attention_mask = convert_pyg_batch(node_feats, mol["structure"].batch, max_n_nodes=self.max_n_nodes)
        h = BaseModelOutput(
            last_hidden_state=h,
            hidden_states=None,
            attentions=None
        )
        return h, encoder_attention_mask

    def decode(self, mol, num_beams, max_length):
        h, encoder_attention_mask = self.encode(mol)
        return self.generate_model.decode(
            encoder_outputs=h,
            encoder_attention_mask=encoder_attention_mask,
            num_beams=num_beams,
            max_length=max_length
        )

class GraphEnhancedMolCapModel(nn.Module):
    def __init__(self, config, all_config):
        super(GraphEnhancedMolCapModel, self).__init__()
        self.generate_model = MolT5(config["text"], all_config)
        self.graph_encoder = SUPPORTED_MOL_ENCODER[config["graph"]["name"]](config["graph"], all_config)
        if "init_checkpoint" in config["graph"]:
            ckpt = torch.load(config["graph"]["init_checkpoint"])
            if "param_key" in config["graph"]:
                ckpt = ckpt[config["graph"]["param_key"]]
            self.graph_encoder.load_state_dict(ckpt, strict=False)
        # if config["graph"]["stop_grad"]:
        #     for k, v in self.graph_encoder.named_parameters():
        #         v.requires_grad = False
        self.graph_projector = nn.Sequential(
            nn.Linear(config["graph"]["output_dim"], self.generate_model.hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(self.generate_model.hidden_size, self.generate_model.hidden_size)
        )

        self.max_n_nodes = config["graph"]["max_n_nodes"]
        # self.use_node_embeds = config["graph"]["max_n_nodes"] > 0
        self.use_node_embeds = False

    def forward(self, mol, switches=None):
        h, encoder_attention_mask = self.encode(mol, switches=switches)
        labels = mol["text"]["input_ids"].masked_fill(~mol["text"]["attention_mask"].bool(), -100)
        return self.generate_model(
            encoder_outputs=h,
            encoder_attention_mask=encoder_attention_mask,
            decoder_attention_mask=mol["text"]["attention_mask"],
            labels=labels,
            switches=switches
        )

    def decode(self, mol, num_beams, max_length, switches=None):
        h, encoder_attention_mask = self.encode(mol, switches=switches)
        return self.generate_model.decode(
            encoder_outputs=h,
            encoder_attention_mask=encoder_attention_mask,
            num_beams=num_beams,
            max_length=max_length,
            switches=switches
        )

    def decode_ids(self, mol, num_beams, max_length, switches=None):
        h, encoder_attention_mask = self.encode(mol,switches=switches)
        return self.generate_model.decode_ids(
            encoder_outputs=h,
            encoder_attention_mask=encoder_attention_mask,
            num_beams=num_beams,
            max_length=max_length,
            switches=switches
        )

    def get_embedding(self, mol):
        B, _ = mol["structure"]["SMILES"]["attention_mask"].shape
        device = mol["structure"]["SMILES"]["attention_mask"].device
        if "MoMu" in self.graph_encoder.__class__.__name__:
            graph_feats, node_feats = self.graph_encoder.graph_encoder(mol["structure"]["graph"])
        else:
            graph_feats, node_feats = self.graph_encoder.structure_encoder(mol["structure"]["graph"])
        node_feats, node_attention_mask = to_dense_batch(node_feats, mol["structure"]["graph"].batch)
        node_feats = self.graph_projector(node_feats)
        h = BaseModelOutput(
            #last_hidden_state=torch.cat([graph_feats.unsqueeze(1), node_feats, smi_feats], dim=1),
            last_hidden_state=node_feats,
            hidden_states=None,
            attentions=None
        )
        return h['last_hidden_state']

    def encode(self, mol, switches=None):
        B, _ = mol["structure"]["SMILES"]["attention_mask"].shape
        device = mol["structure"]["SMILES"]["attention_mask"].device
        smi_feats = self.generate_model.encode(mol["structure"]["SMILES"]) # we don't edit the smiles
        if self.use_node_embeds:
            graph_feats, node_feats = self.graph_encoder.encode_mol(mol["structure"]["graph"], proj=False, return_node_feats=True, switches=switches, seg_ids=mol['structure']['seg_ids'])
            graph_feats = self.graph_projector(graph_feats)
            node_feats, node_attention_mask = convert_pyg_batch(node_feats, mol["structure"]["graph"].batch, self.max_n_nodes)
            node_feats = self.graph_projector(node_feats)
            h = BaseModelOutput(
                #last_hidden_state=torch.cat([graph_feats.unsqueeze(1), node_feats, smi_feats], dim=1),
                last_hidden_state=torch.cat([graph_feats.unsqueeze(1), node_feats], dim=1),
                hidden_states=None,
                attentions=None
            )
            #encoder_attention_mask = torch.cat([torch.ones(B, 1).to(device), node_attention_mask, mol["structure"]["SMILES"]["attention_mask"]], dim=1)
            encoder_attention_mask = torch.cat([torch.ones(B, 1).to(device), node_attention_mask], dim=1)
        else: # use smi_feats
            if "MoMu" in self.graph_encoder.__class__.__name__ :
                graph_feats, node_feats = self.graph_encoder.graph_encoder(mol["structure"]["graph"], switches=switches, seg_ids=mol['structure']['seg_ids'])
            else:
                graph_feats, node_feats = self.graph_encoder.structure_encoder(mol["structure"]["graph"], switches=switches, seg_ids=mol['structure']['seg_ids'])
            graph_feats = self.graph_projector(graph_feats)
            h = BaseModelOutput(
                last_hidden_state=torch.cat([graph_feats.unsqueeze(1), smi_feats], dim=1),
                hidden_states=None,
                attentions=None
            )
            encoder_attention_mask = torch.cat([torch.ones(B, 1).to(device), mol["structure"]["SMILES"]["attention_mask"]], dim=1)
            
        return h, encoder_attention_mask