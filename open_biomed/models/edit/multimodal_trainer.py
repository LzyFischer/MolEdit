from easyeditor.trainer.BaseTrainer import *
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

LOG = logging.getLogger(__name__)


class MultimodalTrainer(BaseTrainer):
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

    def edit_step(self, batch, training: bool):
        self.model.train(training)
        self.original_model.train(training)

        with torch.no_grad():
            base_outputs = self.model(batch["loc"])
            if not isinstance(base_outputs, torch.Tensor):
                base_logits = base_outputs.logits
            else:  
                base_logits = base_outputs
            edit_outputs = self.model(batch["edit_inner"])
            if not isinstance(edit_outputs, torch.Tensor):
                edit_logits = edit_outputs.logits
            else:
                edit_logits = edit_outputs
        
        # Do the edit

        start = time.time()
        edited_model, model_info = self.model.edit(batch["edit_inner"])
        edit_time = time.time() - start

        with torch.set_grad_enabled(training):
            post_edit_outputs = edited_model(batch["edit_inner"])
            
            if not isinstance(post_edit_outputs, torch.Tensor):
                post_edit_logits = post_edit_outputs.logits
                post_batch_labels = batch["edit_inner"]["text"]["input_ids"]
            else:
                post_edit_logits = post_edit_outputs
                post_batch_labels = batch["edit_inner"]["text"]["input_ids"]

            l_edit = post_edit_outputs["loss"]            
            # Collect some useful metrics
            with torch.no_grad():
                post_edit_dict = {'nll': l_edit}
            
            post_base_outputs = edited_model(batch["loc"])
            if not isinstance(post_base_outputs, torch.Tensor):
                post_base_logits = post_base_outputs.logits
                kl_mask = torch.ones(post_base_logits.shape[0], post_base_logits.shape[1]).to(post_base_logits.device)
            else:
                post_base_logits = post_base_outputs
                kl_mask = torch.ones(post_base_logits.shape[0], post_base_logits.shape[1]).to(post_base_logits.device)
            l_loc = kl_loc_loss(base_logits.detach(), post_base_logits, mask=kl_mask)

        if self.config.alg == "SERAC_MULTI":
            l_total_edit = self.config.cedit * l_edit + self.config.cloc * l_loc
        else:
            l_total_edit = self.config.cedit * l_edit + self.config.cloc * l_loc
        
        if training and self.config.alg != 'ft':
            safe_backward(l_total_edit, self.model.outer_parameters(), self.config.accumulate_bs, allow_unused=True)

        # Evaluate the edit
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'])
        from transformers import T5Tokenizer
        tokenizer = T5Tokenizer.from_pretrained(self.config.cfg['network']['text']['model_name_or_path'], max_length=512)
        # Edit reliability
        edit_logits_ids = edit_logits.argmax(dim=-1)
        post_edit_ids = post_edit_logits.argmax(dim=-1)
        post_batch_ids = post_batch_labels

        edit_logits_ids[edit_logits_ids == 37] = 1
        edit_outputs = tokenizer.batch_decode(edit_logits_ids, skip_special_tokens=True)[0]
        post_edit_ids[post_edit_ids == 37] = 1
        try:
            post_edit_outputs = tokenizer.batch_decode(post_edit_ids, skip_special_tokens=True)[0]
        except:
            post_edit_ids[post_edit_ids == post_edit_ids.max()] = 1
            pdb.set_trace()
            post_edit_outputs = tokenizer.batch_decode(post_edit_ids, skip_special_tokens=True)[0]
        post_batch_outputs = tokenizer.batch_decode(post_batch_ids, skip_special_tokens=True)[0]
        
        
        edit_rouges = scorer.score(post_batch_outputs, post_edit_outputs)
        edit_rouges = {k: v.fmeasure for k, v in edit_rouges.items()}
        print(f"Edit reliability: {edit_rouges}")
        print(f'edit_outputs: {edit_outputs} \n post_edit_outputs: {post_edit_outputs} \n post_batch_outputs: {post_batch_outputs}\n')
        # Text locality
        post_base_logits_softmax_top_k = torch.topk(torch.nn.functional.softmax(post_base_logits, dim=-1), k=1, dim=-1).indices
        base_logits_softmax_top_k = torch.topk(torch.nn.functional.softmax(base_logits, dim=-1), k=1, dim=-1).indices
        


        info_dict = {}
        info_dict['loss/edit'] = l_edit.item()
        info_dict['loss/loc'] = l_loc.item()

        info_dict["time/edit"] = edit_time
        info_dict['edit/rouge1'] = edit_rouges['rouge1']
        info_dict['edit/rouge2'] = edit_rouges['rouge2']
        info_dict['edit/rougeL'] = edit_rouges['rougeL']
        info_dict["loc/acc"] = sum(post_base_logits_softmax_top_k.view(-1) == base_logits_softmax_top_k.view(-1))/post_base_logits_softmax_top_k.view(-1).shape[0]
        
        
        l_base = torch.tensor(0.0)
        l_total = l_total_edit + self.config.cbase * l_base

        info_dict["loss/total"] = l_total.item()
        info_dict["loss/total_edit"] = l_total_edit.item()
        info_dict["memory/alloc_max"] = torch.cuda.max_memory_allocated()
        info_dict["memory/res_max"] = torch.cuda.max_memory_reserved()
        info_dict = {**info_dict, **model_info}

        return l_total, l_edit, l_loc, l_base, info_dict

    def train_step(self, batch):
        l_total, l_edit, l_loc, l_base, info_dict = self.edit_step(
            batch, training=True
        )

        if self.global_iter > 0 and self.global_iter % self.config.accumulate_bs == 0:
            grad = torch.nn.utils.clip_grad_norm_(
                self.model.outer_parameters(),
                self.config.grad_clip,
                error_if_nonfinite=True,
            )
            info_dict['grad'] = grad.item()

            self.opt.step()
            self.opt.zero_grad()

            if self.lr_opt is not None:
                self.lr_opt.step()
                self.lr_opt.zero_grad()

                for lr_idx, lr in enumerate(self.model.edit_lrs):
                    info_dict[f'lr/lr{lr_idx}'] = lr.item()

        return info_dict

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
        
        for val_step, batch in enumerate(self.val_loader):
            if val_step >= steps:
                break
            _, _, _, _, info_dict = self.edit_step(batch, training=False)
            pdb.set_trace()
            averager.add(info_dict)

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

        return stats
        