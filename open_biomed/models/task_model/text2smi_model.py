import json
import torch
import torch.nn as nn

from transformers.modeling_outputs import BaseModelOutput

from models import SUPPORTED_TEXT_ENCODER
from models.multimodal.molt5 import MolT5

import pdb

class Text2SMILESModel(nn.Module):
    def __init__(self, config, all_config=None):
        super(Text2SMILESModel, self).__init__()
        self.generate_model = MolT5(config["smiles"], all_config=all_config)
        if "text" in config:
            if "config_path" in config["text"]:
                text_config = json.load(open(config["text"]["config_path"]))
                text_config["name"] = config["text"]["name"]
                text_config["use_num_layers"] = config["text"]["use_num_layers"]
            else:
                text_config = config["text"]
            self.text_encoder = SUPPORTED_TEXT_ENCODER[config["text"]["name"]](text_config, all_config=all_config)
            if "init_checkpoint" in config["text"]:
                pdb.set_trace()
                ckpt = torch.load(config["text"]["init_checkpoint"])
                if "param_key" in config["text"]:
                    ckpt = ckpt[config["text"]["param_key"]]
                self.text_encoder.load_state_dict(ckpt, strict=False)
            self.text_projector = nn.Sequential(
                nn.Linear(config["text"]["output_dim"], self.generate_model.hidden_size),
                nn.ReLU(inplace=True),
                nn.Linear(self.generate_model.hidden_size, self.generate_model.hidden_size)
            )
        else:
            self.text_encoder = None

    def forward(self, mol, switches=None):
        h, encoder_attention_mask = self._encode_text(mol, switches=switches)
        labels = mol["structure"]["input_ids"].masked_fill(~mol["structure"]["attention_mask"].bool(), -100)
        return self.generate_model(
            encoder_outputs=h,
            encoder_attention_mask=encoder_attention_mask,
            decoder_attention_mask=mol["structure"]["attention_mask"],
            labels=labels,
            switches=switches
        )

    def decode(self, mol, num_beams, max_length):
        h, encoder_attention_mask = self._encode_text(mol)
        return self.generate_model.decode(
            encoder_outputs=h,
            encoder_attention_mask=encoder_attention_mask,
            num_beams=num_beams,
            max_length=max_length
        )
    
    def decode_ids(self, mol, num_beams, max_length, switches=None):
        h, encoder_attention_mask = self._encode_text(mol, switches=switches) # switch encoder due to the expert later
        return self.generate_model.decode_ids(
            encoder_outputs=h,
            encoder_attention_mask=encoder_attention_mask,
            num_beams=num_beams,
            max_length=max_length,
            switches=switches
        )

    def _encode_text(self, mol, switches=None):
        if self.text_encoder is not None:
            text_feats = self.text_encoder.encode_text(mol["text"], return_cls=False, proj=False, switches=switches)
            text_feats = self.text_projector(text_feats)
        else:
            text_feats = self.generate_model.encode(mol["text"], switches=switches)
        h = BaseModelOutput(
            last_hidden_state=text_feats,
            hidden_states=None,
            attentions=None
        )
        text_attention_mask = mol["text"]["attention_mask"]
        return h, text_attention_mask
    
    def get_embedding(self, mol):
        if self.text_encoder is not None:
            text_feats = self.text_encoder.encode_text(mol["text"], return_cls=False, proj=False)
            text_feats = self.text_projector(text_feats)
        else:
            text_feats = self.generate_model.encode(mol["text"])
        h = BaseModelOutput(
            last_hidden_state=text_feats,
            hidden_states=None,
            attentions=None
        )
        return h['last_hidden_state']