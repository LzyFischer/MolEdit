from easyeditor.trainer.BaseTrainerSmi import *
import json
import logging
import os
import shutil
import tempfile
import time

import torch
from easyeditor.trainer.losses import kl_loc_loss
from omegaconf import OmegaConf
from torch.utils.data import Dataset
from easyeditor.trainer.utils import (
    EarlyStopper,
    RunningStatAverager,
    _logits,
    formatted_timestamp,
    safe_backward,
    time_delta_seconds,
)

from nltk.translate.bleu_score import corpus_bleu
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import corpus_bleu
from Levenshtein import distance as lev
from rdkit.Chem import AllChem, MACCSkeys
from rdkit import Chem, RDLogger, DataStructs

LOG = logging.getLogger(__name__)


class SmiEditTrainer(BaseTrainerSmi):
    def __init__(self, config, train_set: Dataset, val_set: Dataset):
        super().__init__(config, train_set, val_set)

        if hasattr(self.model, "edit_lrs") and not self.config.eval_only:
            self.lr_opt = self.OptimizerClass([self.model.edit_lrs], config.lr_lr)
            if self.archive is not None:
                self.lr_opt.load_state_dict(self.archive["lr_opt"])
        else:
            self.lr_opt = None

        if hasattr(self.config, "ft"):
            if getattr(self.config.ft, "use_locality", False):
                batch = next(self.edit_gen)
                self.model.loc_ids = batch["loc"]["input_ids"]
                self.model.loc_masks = batch["loc"]["attention_mask"]
        from transformers import T5Tokenizer
        self.tokenizer = T5Tokenizer.from_pretrained(self.config.cfg['network']['smiles']['model_name_or_path'], max_length=512)

    def edit_step(self, batch, training: bool, log_output: bool = False):

        self.model.train(training)
        self.original_model.train(training)

        with torch.no_grad():
            # loc ids
            base_outputs = self.original_model(batch["loc"])
            if not isinstance(base_outputs, torch.Tensor):
                base_logits = base_outputs.logits
            else:  
                base_logits = base_outputs

            # rpr ids
            if log_output == True:
                # edit_outputs = self.model(batch["edit_inner"])
                # rpr_outputs = self.model(batch['rpr'])
                # rpr_logits = rpr_outputs.logits
                # rpr_ids = self.model.decode_ids(batch['rpr'], num_beams=1, max_length=512)
                # edit ids
                base_ids = self.original_model.decode_ids(batch["loc"], num_beams=1, max_length=512)

        
        # editing
        start = time.time()
        edited_model, model_info = self.model.edit(batch["edit_inner"])
        edit_time = time.time() - start

        # generate postedit outputs and get ids
        with torch.set_grad_enabled(training):
            post_edit_outputs = edited_model(batch["edit_inner"])
            # generate postedit for target
            post_edit_logits = post_edit_outputs.logits
            l_edit = post_edit_outputs.loss         
            
            # generate postedit for locality # could consider change label to output before editing
            post_base_outputs = edited_model(batch["loc"])
            post_base_logits = post_base_outputs.logits
            kl_mask = torch.ones(post_base_logits.shape[0], post_base_logits.shape[1]).to(post_base_logits.device)
            l_loc = kl_loc_loss(base_logits.detach(), post_base_logits, mask=kl_mask)


        if self.config.alg == "SERAC_MULTI":
            l_total_edit = self.config.cedit * l_edit + self.config.cloc * l_loc
        else:
            l_total_edit = self.config.cedit * l_edit + self.config.cloc * l_loc

    
        if training and self.config.alg != 'ft':
            safe_backward(l_total_edit, self.model.outer_parameters(), self.config.accumulate_bs, allow_unused=True)

        if log_output == True:
            #### get ids
            post_batch_ids = batch["edit_inner"]["structure"]["input_ids"]
            # edit_ids = self.model.decode_ids(batch["edit_inner"], num_beams=5, max_length=512)
            post_edit_ids = edited_model.decode_ids(batch["edit_inner"], num_beams=1, max_length=512)
            post_base_ids = edited_model.decode_ids(batch["loc"], num_beams=1, max_length=512)

            ####  get output
            # edit_outputs = self.tokenizer.batch_decode(edit_ids, num_beams=5, skip_special_tokens=True)
            post_edit_outputs = self.tokenizer.batch_decode(post_edit_ids, num_beams=1, skip_special_tokens=True)
            gt_outputs = self.tokenizer.batch_decode(post_batch_ids, num_beams=1, skip_special_tokens=True)
            # origin_label = batch["rpr"]["structure"]["input_ids"]
            # origin_outputs = self.tokenizer.batch_decode(origin_label, num_beams=5, skip_special_tokens=True)
            # locality
            post_base_outputs = self.tokenizer.batch_decode(post_base_ids, num_beams=1, skip_special_tokens=True)
            base_outputs = self.tokenizer.batch_decode(base_ids, num_beams=1, skip_special_tokens=True)
            # rephrase
            post_rpr_ids = edited_model.decode_ids(batch['rpr'], num_beams=1, max_length=512)
            post_rpr_outputs = self.tokenizer.batch_decode(post_rpr_ids, skip_special_tokens=True)
            # rpr_outputs = self.tokenizer.batch_decode(rpr_ids, skip_special_tokens=True)


        # logging info dict
        post_base_logits_softmax_top_k = torch.topk(torch.nn.functional.softmax(post_base_logits, dim=-1), k=1, dim=-1).indices
        base_logits_softmax_top_k = torch.topk(torch.nn.functional.softmax(base_logits, dim=-1), k=1, dim=-1).indices
        
        info_dict = {}
        info_dict['loss/edit'] = l_edit.item()
        info_dict['loss/loc'] = l_loc.item()
        info_dict["time/edit"] = edit_time
        info_dict["loc/acc"] = sum(post_base_logits_softmax_top_k.view(-1) == base_logits_softmax_top_k.view(-1))/post_base_logits_softmax_top_k.view(-1).shape[0]
        
        l_base = torch.tensor(0.0)
        l_total = l_total_edit + self.config.cbase * l_base

        info_dict["loss/total"] = l_total.item()
        info_dict["loss/total_edit"] = l_total_edit.item()
        info_dict["memory/alloc_max"] = torch.cuda.max_memory_allocated()
        info_dict["memory/res_max"] = torch.cuda.max_memory_reserved()
        info_dict = {**info_dict, **model_info}

        # logging output dict
        output_dict = {}
        if log_output == True:
            output_dict = {
                # "edit_output": edit_outputs,
                "post_edit_output": post_edit_outputs,
                "gt_output": gt_outputs,
                "base_output": base_outputs,
                "post_base_output": post_base_outputs,
                # "rpr_output": rpr_outputs,
                "post_rpr_output": post_rpr_outputs
            }

        return l_total, l_edit, l_loc, l_base, info_dict, output_dict

    def train_step(self, batch, log_output: bool = False):
        l_total, l_edit, l_loc, l_base, info_dict, output_dict = self.edit_step(
            batch, training=True, log_output=log_output
        )

        if self.global_iter > 0 and self.global_iter % self.config.accumulate_bs == 0:
            grad = torch.nn.utils.clip_grad_norm_(
                self.model.outer_parameters(),
                self.config.grad_clip,
                error_if_nonfinite=True,
            )
            info_dict['grad'] = grad.item()

            # pdb.set_trace() # Here is the step of the MEND params
            self.opt.step()
            self.opt.zero_grad()

            if self.lr_opt is not None:
                self.lr_opt.step()
                self.lr_opt.zero_grad()

                for lr_idx, lr in enumerate(self.model.edit_lrs):
                    info_dict[f'lr/lr{lr_idx}'] = lr.item()

        return info_dict, output_dict

    def _inline_validation_log(self, step, stats, start_time, steps):
        elapsed = (time.time() - start_time) / (step + 1)
        prog = f"{step+1}/{steps}".ljust(20)
        inner_acc = f"{stats['loss/edit_val']:<12.5f}"
        outer_acc = f"{stats['loss/loc_val']:<12.5f}"
        # image_acc = f"{stats['image_rephrase/acc_val']:<12.5f}"
        loc_acc = f"{stats['loc/acc_val']:<12.5f}"
        # loc_image_acc = f"{stats['image_loc/acc_val']:<12.5f}"

        LOG.info(
          f"Step {prog} outer_acc: {outer_acc} inner_acc: {inner_acc} it_time: {elapsed:.4f} loc_acc: {loc_acc}"
        )

    def validate(self, steps=None, log: bool = False):
        if steps is None or steps > len(self.val_set):
            steps = len(self.val_set)

        if log:
            LOG.info(f"Beginning evaluation for {steps} steps...")
        averager = RunningStatAverager("val")

        start_time = time.time()
        
        output_list = []
        for val_step, batch in tqdm(enumerate(self.val_loader)):
            if val_step >= steps:
                break
            _, _, _, _, info_dict, output_dict = self.edit_step(batch, training=False, log_output=True)
            averager.add(info_dict)
            output_list.append(output_dict)

            # log steps 
            if (
                log
                and (val_step + 1) % self.config.log_interval == 0
            ):
                self._inline_validation_log(
                    val_step, averager.average(), start_time, steps
                )

        if log:
            self._inline_validation_log(val_step, averager.average(), start_time, steps)
        elapsed = time.time() - start_time
        stats = averager.average()
        stats["eval_time/elapsed"] = elapsed
        stats["eval_time/average"] = elapsed / steps

        # end of epoch, prossess output_list, and generate evaluate info
        # edit_outputs = [item['edit_output'] for item in output_list]
        # edit_outputs = [item for sublist in edit_outputs for item in sublist]
        edit_outputs = None
        post_edit_outputs = [item['post_edit_output'] for item in output_list]
        post_edit_outputs = [item for sublist in post_edit_outputs for item in sublist]
        gt_outputs = [item['gt_output'] for item in output_list]
        gt_outputs = [item for sublist in gt_outputs for item in sublist]
        base_outputs = [item['base_output'] for item in output_list]
        base_outputs = [item for sublist in base_outputs for item in sublist]
        post_base_outputs = [item['post_base_output'] for item in output_list]
        post_base_outputs = [item for sublist in post_base_outputs for item in sublist]
        # rpr_outputs = [item['rpr_output'] for item in output_list]
        # rpr_outputs = [item for sublist in rpr_outputs for item in sublist]
        rpr_outputs = None
        post_rpr_outputs = [item['post_rpr_output'] for item in output_list]  
        post_rpr_outputs = [item for sublist in post_rpr_outputs for item in sublist]

        self.evaluate_smi(edit_outputs, gt_outputs, base_outputs, post_edit_outputs, post_base_outputs, rpr_outputs, post_rpr_outputs)

        return stats
        