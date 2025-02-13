import torch
import torch.nn as nn

from transformers import T5Tokenizer
from models.multimodal.modeling_t5 import T5ForConditionalGeneration
from models.base_models import MolEncoder, TextEncoder
import pdb
from accelerate import Accelerator

class MolT5(MolEncoder, TextEncoder):
    def __init__(self, config, all_config=None):
        super(MolT5, self).__init__()

        ## update config
        t5_config = T5ForConditionalGeneration.config_class.from_pretrained(config['model_name_or_path'])
        try:
            t5_config.update({'is_lora': config['is_lora'], 'lora_attn_alpha': config['lora_attn_alpha'], 
            'lora_dropout': config['lora_dropout'], 'lora_r_dropout': config['lora_r_dropout'], 
            'lora_expert_num': config['lora_expert_num'], 'lora_layer': config['lora_layer'], 'moe_lora': config['moe_lora'], 'all_config': all_config})
        except:
            t5_config.update({'is_lora': None, 'lora_attn_alpha': None, 
            'lora_dropout': None, 'lora_r_dropout': None, 
            'lora_expert_num': None, 'lora_layer': None, 'moe_lora': config['moe_lora'], 'all_config': all_config})

        self.main_model = T5ForConditionalGeneration.from_pretrained(config['model_name_or_path'], config=t5_config)
        self.tokenizer = T5Tokenizer.from_pretrained(config['model_name_or_path'])
        # if "stop_grad" in config:
        #     for k, v in self.main_model.named_parameters():
        #         v.requires_grad = False
        self.hidden_size = self.main_model.config.hidden_size
        self.output_dim = self.hidden_size
        self.config = config

        # self.accelerator = Accelerator()
        # self.main_model, self.tokenizer = self.accelerator.prepare(self.main_model, self.tokenizer)

    def forward(self, encoder_outputs, encoder_attention_mask, decoder_attention_mask, labels, switches=None):
        return self.main_model(encoder_outputs=encoder_outputs,attention_mask=encoder_attention_mask,decoder_attention_mask=decoder_attention_mask,labels=labels, switches=switches
        )
        
    def encode(self, text):
        return self.main_model.encoder(**text).last_hidden_state

    def decode(self, encoder_outputs, encoder_attention_mask, num_beams, max_length, switches=None):
        outputs = self.main_model.generate(
            encoder_outputs = encoder_outputs,  
            attention_mask = encoder_attention_mask, 
            num_beams=num_beams,
            max_new_tokens=max_length,
            switches=switches
        )
        return self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
    
    def decode_ids(self, encoder_outputs, encoder_attention_mask, num_beams, max_length, switches=None):
        outputs = self.main_model.generate(encoder_outputs = encoder_outputs,  attention_mask = encoder_attention_mask, num_beams=num_beams,max_new_tokens=max_length, switches=switches, use_cache=True)
        return outputs

    def encode_mol(self, mol):
        return self.encode(mol)

    def encode_text(self, text, switches=None):
        return self.main_model.encoder(**text, switches=switches)