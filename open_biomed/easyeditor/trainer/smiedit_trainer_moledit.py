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
    binary_segmentation_loss,
    Segmentor,
    get_segment_ids
)

from nltk.translate.bleu_score import corpus_bleu
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import corpus_bleu
from Levenshtein import distance as lev
from rdkit.Chem import AllChem, MACCSkeys
from rdkit import Chem, RDLogger, DataStructs

from torch.nn import functional as F

LOG = logging.getLogger(__name__)


class SmiEditTrainerMolEdit(BaseTrainerSmi):
    def __init__(self, config, train_set: Dataset, val_set: Dataset):
        # super().__init__(config, train_set, val_set)
        LOG.info(f'Config: {config}')
        self.config = config
        model_ = get_model(self.config)
        # from util.alg_train_dict import ALG_TRAIN_DICT
        # self.alg_module = ALG_TRAIN_DICT[config.alg.upper()]
        # LOG.info(f"Loading class {config.alg.upper()} from module {self.alg_module}")
        # self.model = self.alg_module(model_, config, lambda: copy.deepcopy(model_))
        self.original_model = model_
        self.original_model.to(self.config.device)


        # if config.train_base:
        #     self.original_model = self.model.model_constructor()
        #     self.original_model.load_state_dict(self.model.model.state_dict())
        #     self.original_model.to(self.config.device)
        # else:
        #     self.original_model = self.model.model


        self.train_set = train_set
        self.val_set = val_set

        if 'minigpt4' in self.config.model_name.lower() or 'blip2' in self.config.model_name.lower():
            collate_fn = train_set.collate_fn
        elif 't5' in self.config.model_class.lower():
            collate_fn = train_set.collate_fn
        elif 'gpt' in self.config.model_class.lower():
            collate_fn = train_set.collate_gpt_fn
        elif 'llama' in self.config.model_class.lower():
            collate_fn = train_set.collate_gpt_fn
        elif 'automodel' in self.config.model_class.lower():
            collate_fn = train_set.collate_gpt_fn
        elif 'qwen' in self.config.model_name.lower():
            collate_fn = train_set.collate_gpt_fn
        elif 'mistral' in self.config.model_name.lower():
            collate_fn = train_set.collate_gpt_fn
        elif 'momu' in self.config.model_name.lower():
            collate_fn = train_set.collate_fn
        elif 'molfm' in self.config.model_name.lower():
            collate_fn = train_set.collate_fn
        else:
            raise NotImplementedError(f'Model {self.config.model_class} not supported yet.')

        self.train_loader = DataLoader(train_set, batch_size=self.config.batch_size,
                                       shuffle=True, collate_fn=collate_fn)
        self.val_loader = DataLoader(val_set, batch_size=self.config.val_batch_size,
                                       shuffle=False, collate_fn=collate_fn)

        self.pretrain_loader = DataLoader(train_set, batch_size=64, shuffle=True, collate_fn=collate_fn)

        if self.config.eval_only:
            # Eval once and quit
            self.config.max_iters = 0

        if config.archive is not None and False:
            archive, config.archive = load_archive(str(config.archive))
            self.model.load_state_dict(archive["model"])
            del archive["model"]
            if not self.config.eval_only:
                self.opt.load_state_dict(archive["opt"])
            try:
                del archive["opt"]
            except:
                pass

            self.archive = (
                archive  # Save for later to load e.g. lr_opt params if they exist
            )
        else:
            self.archive = None

        model_dir = os.path.join(config.results_dir, "models", config.alg)
        if not (self.config.debug and not self.config.save) and not os.path.exists(model_dir):
            os.makedirs(model_dir)
        safe_model_name = self.config.model_name.split("/")[-1]  # Make sure no slashes
        self.save_path = f"{model_dir}/{str(self.config.args.seed)}_{safe_model_name}"

        self.start_time = formatted_timestamp()

        # if hasattr(self.model, "edit_lrs") and not self.config.eval_only and False:
        #     self.lr_opt = self.OptimizerClass([self.model.edit_lrs], config.lr_lr)
        #     if self.archive is not None:
        #         self.lr_opt.load_state_dict(self.archive["lr_opt"])
        # else:
        #     self.lr_opt = None

        from transformers import T5Tokenizer
        self.tokenizer = T5Tokenizer.from_pretrained(self.config.cfg['network']['smiles']['model_name_or_path'], max_length=128)

        self.embedding_memory = []
        self.switches = [None, None]
        self.switch_choices = []

    def load_state_dict(self, state_dict, strict: bool = True):
        config = state_dict["model_config"]
        del state_dict["model_config"]
        res = super().load_state_dict(state_dict, False)
        # We should only have missing keys for the model, and no unexpected keys
        assert (
            len([k for k in res.missing_keys if not k.startswith("model.")]) == 0
        ), "Should only have missing keys for model, got " + str(
            [k for k in res.missing_keys if not k.startswith("model.")]
        )
        assert len(res.unexpected_keys) == 0, "Shouldn't have any unexpected keys"
        return res

    def save_state(self, stats):
        if (self.config.debug and not self.config.save) or self.config.eval_only:
            return

        obj = {
            "model": self.model.state_dict(),
            "opt": self.opt.state_dict() if self.config.alg!='MALMEN' else self.model.opt.state_dict(),
            # "lr_opt": self.lr_opt.state_dict() if self.lr_opt is not None else None,
            "val_stats": stats,
            "start_time": self.start_time,
            "elapsed_time": time_delta_seconds(self.start_time),
            "step": self.global_iter,
        }
        LOG.info(f"Saving model to {self.save_path}")

        if os.path.exists(self.save_path):
            bk_path = f"{self.save_path}.bk"
            LOG.info(f"Moving old archive to {bk_path}")
            os.rename(self.save_path, bk_path)

        torch.save(obj, self.save_path)
        LOG.info("Write complete.")

    def echo(self, train_step, info_dict, pretty=False):
        if not self.config.silent:
            sep = "\n" if pretty else "; "

            def key_format(k):
                return k.ljust(20) if pretty else k

            LOG.info(f"Step {train_step}:")
            LOG.info(
                sep.join([f"{key_format(k)}: {v: 0.5f}" for k, v in info_dict.items()])
            )


    def edit_step(self, batch, training: bool, log_output: bool = False):
        self.model.train(training)
        self.original_model.train(training)

        self.model.train(training)

        with torch.no_grad():
            self.model.eval()
            self.original_model.eval()
            # loc ids
            base_outputs = self.original_model(batch["loc"])
            if not isinstance(base_outputs, torch.Tensor):
                base_logits = base_outputs.logits
            else:  
                base_logits = base_outputs
            # rpr ids
            if log_output == True:
                base_ids = self.original_model.decode_ids(batch["loc"], num_beams=1, max_length=128) # this is super slow

        self.model.train(training)
        # generate postedit outputs and get ids
        with torch.set_grad_enabled(training):
            train_switches = torch.ones(batch["edit_inner"]["structure"]["input_ids"].shape[0]).to(self.config.device)
            self.switches[1] = train_switches
            post_edit_outputs = self.model(batch["edit_inner"], switches=self.switches)
            # generate postedit for target
            post_edit_logits = post_edit_outputs.logits
            l_edit = post_edit_outputs.loss         
            # for name, param in self.model.named_parameters():
            #     if param.requires_grad:
            #         print(name)
            # pdb.set_trace()
            # generate postedit for locality # could consider change label to output before editing
            post_base_outputs = self.model(batch["loc"], switches=self.switches)
            post_base_logits = post_base_outputs.logits
            kl_mask = torch.ones(post_base_logits.shape[0], post_base_logits.shape[1]).to(post_base_logits.device)
            l_loc = kl_loc_loss(base_logits.detach(), post_base_logits, mask=kl_mask)


        l_total_edit = self.config.cedit * l_edit + self.config.cloc * l_loc
        l_total_edit.backward()
        # if training and self.config.alg != 'ft':
            # safe_backward(l_total_edit, self.model.outer_parameters(), self.config.accumulate_bs, allow_unused=True)

        if log_output == True:
            #### get ids
            self.model.eval()
            self.original_model.eval()
            post_gt_ids = batch["edit_inner"]["structure"]["input_ids"][:, :128]
            # edit_ids = self.model.decode_ids(batch["edit_inner"], num_beams=5, max_length=128)
            edit_switches = self.cal_switches(batch["edit_inner"])
            self.switches[1] = edit_switches
            post_edit_ids = self.model.decode_ids(batch["edit_inner"], num_beams=1, max_length=128, switches=self.switches)
            base_switches = self.cal_switches(batch["loc"])
            self.switches[1] = base_switches
            post_base_ids = self.model.decode_ids(batch["loc"], num_beams=1, max_length=128, switches=self.switches)

            ####  get output
            # edit_outputs = self.tokenizer.batch_decode(edit_ids, num_beams=5, skip_special_tokens=True)
            post_edit_outputs = self.tokenizer.batch_decode(post_edit_ids, num_beams=1, skip_special_tokens=True)
            gt_outputs = self.tokenizer.batch_decode(post_gt_ids, num_beams=1, skip_special_tokens=True)
            # origin_label = batch["rpr"]["structure"]["input_ids"]
            # origin_outputs = self.tokenizer.batch_decode(origin_label, num_beams=5, skip_special_tokens=True)
            # locality
            post_base_outputs = self.tokenizer.batch_decode(post_base_ids, num_beams=1, skip_special_tokens=True)
            base_outputs = self.tokenizer.batch_decode(base_ids, num_beams=1, skip_special_tokens=True)
            # rephrase
            rpr_switches = self.cal_switches(batch['rpr'])
            self.switches[1] = rpr_switches
            post_rpr_ids = self.model.decode_ids(batch['rpr'], num_beams=1, max_length=128, switches=self.switches)
            post_rpr_outputs = self.tokenizer.batch_decode(post_rpr_ids, skip_special_tokens=True)
            # rpr_outputs = self.tokenizer.batch_decode(rpr_ids, skip_special_tokens=True)
            # pdb.set_trace()
            LOG.info(f"edit_switches: {edit_switches}, base_switches: {base_switches}, rpr_switches: {rpr_switches}")
            self.switch_choices.append((edit_switches.cpu(), base_switches.cpu(), rpr_switches.cpu()))
            torch.save(self.switch_choices, f"results/switches/smiedit/{self.config.model_name}/{self.config.args.switch_type}/{self.config.args.seed}_{self.global_iter}.pt")

        # logging info dict
        post_base_logits_softmax_top_k = torch.topk(torch.nn.functional.softmax(post_base_logits, dim=-1), k=1, dim=-1).indices
        base_logits_softmax_top_k = torch.topk(torch.nn.functional.softmax(base_logits, dim=-1), k=1, dim=-1).indices
        
        info_dict = {}
        info_dict['loss/edit'] = l_edit.item()
        info_dict['loss/loc'] = l_loc.item()
        # info_dict["time/edit"] = edit_time
        info_dict["loc/acc"] = sum(post_base_logits_softmax_top_k.view(-1) == base_logits_softmax_top_k.view(-1))/post_base_logits_softmax_top_k.view(-1).shape[0]
        
        l_base = torch.tensor(0.0)
        l_total = l_total_edit + self.config.cbase * l_base

        info_dict["loss/total"] = l_total.item()
        info_dict["loss/total_edit"] = l_total_edit.item()
        info_dict["memory/alloc_max"] = torch.cuda.max_memory_allocated()
        info_dict["memory/res_max"] = torch.cuda.max_memory_reserved()
        # info_dict = {**info_dict, **model_info}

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
        if l_edit < 0.001:
            self.should_stop = True

        # if self.global_iter > 0 and self.global_iter % self.config.accumulate_bs == 0:
        #     grad = torch.nn.utils.clip_grad_norm_(
        #         self.model.outer_parameters(),
        #         self.config.grad_clip,
        #         error_if_nonfinite=True,
        #     )
        #     info_dict['grad'] = grad.item()

            # pdb.set_trace() # Here is the step of the MEND params
        self.opt.step()
        self.opt.zero_grad()

            # if self.lr_opt is not None:
            #     self.lr_opt.step()
            #     self.lr_opt.zero_grad()

            #     for lr_idx, lr in enumerate(self.model.edit_lrs):
            #         info_dict[f'lr/lr{lr_idx}'] = lr.item()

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

    def cal_switches(self, batch_one_type_input, threshold=0.90):
        if 'molfm' in self.config.args.config_path:
            threshold = 0.98
        elif 'momu' in self.config.args.config_path:
            threshold = 0.8
        embeddings = self.expertise_embedding(self.original_model.get_embedding(batch_one_type_input), batch_one_type_input['text']['seg_ids'], retain_shape=True) # [batch_size, seg, embedding_dim]
        batch_size = len(embeddings)
        switches = torch.ones(batch_size, dtype=torch.long, device=embeddings[0].device)

        if self.config.args.switch_type == "No":
            return switches
        elif self.config.args.switch_type == "Origin":
            for batch_idx in range(batch_size):
                segment_embeddings = embeddings[batch_idx]
                segment_count = segment_embeddings.shape[0]

                if segment_count == 0:
                    continue

                # Compute cosine similarity with embedding_memory for this sample
                similarity_matrix = F.cosine_similarity(
                    segment_embeddings[:].unsqueeze(0),  # [num_segments, 1, embedding_dim]
                    self.embedding_memory[:].unsqueeze(0),  # [1, num_edits, embedding_dim]
                    dim=-1
                )  # Output: [num_segments, num_edits]
                segment_switches = (similarity_matrix.max(dim=1).values > threshold).long() 
            return switches

        for batch_idx in range(batch_size):
            segment_embeddings = embeddings[batch_idx]
            segment_count = segment_embeddings.shape[0]

            if segment_count == 0:
                continue

            # Compute cosine similarity with embedding_memory for this sample
            similarity_matrix = F.cosine_similarity(
                segment_embeddings[:].unsqueeze(1),  # [num_segments, 1, embedding_dim]
                self.embedding_memory[:].unsqueeze(0),  # [1, num_edits, embedding_dim]
                dim=-1
            )  # Output: [num_segments, num_edits]

            segment_switches = (similarity_matrix.max(dim=1).values > threshold).long() 

            if (segment_switches == 0).any():
                switches[batch_idx] = 0


        # for embeddings_each_sample in embeddings:
        #     for embedding in embeddings_each_sample:
        #         for embedding_each_sample in embedding:
        # # calculate whether there should be switch if similarity of embedding (in batch) to the embedding memory is larger than 0.5
        # similarity_matrix = F.cosine_similarity(embedding[:,-1].unsqueeze(1), self.embedding_memory[:,-1].unsqueeze(0), dim=-1) # batch_size, num_edits
        # switches = -(similarity_matrix.max(dim=1).values > 0.5).long()
        return switches
        
    # def validate(self, steps=None, log: bool = False):
    #     if steps is None or steps > len(self.val_set):
    #         steps = len(self.val_set)

    #     if log:
    #         LOG.info(f"Beginning evaluation for {steps} steps...")
    #     averager = RunningStatAverager("val")

    #     start_time = time.time()
        
    #     output_list = []
    #     for val_step, batch in enumerate(self.val_loader):
    #         if val_step >= steps:
    #             break
            

    #         _, _, _, _, info_dict, output_dict = self.edit_step(batch, training=False, log_output=True, switches=switches)
    #         averager.add(info_dict)
    #         output_list.append(output_dict)

    #         # log steps 
    #         if (
    #             log
    #             and (val_step + 1) % self.config.log_interval == 0
    #         ):
    #             self._inline_validation_log(
    #                 val_step, averager.average(), start_time, steps
    #             )

    #     if log:
    #         self._inline_validation_log(val_step, averager.average(), start_time, steps)
    #     elapsed = time.time() - start_time
    #     stats = averager.average()
    #     stats["eval_time/elapsed"] = elapsed
    #     stats["eval_time/average"] = elapsed / steps

    #     # end of epoch, prossess output_list, and generate evaluate info
    #     # edit_outputs = [item['edit_output'] for item in output_list]
    #     # edit_outputs = [item for sublist in edit_outputs for item in sublist]
    #     edit_outputs = None
    #     post_edit_outputs = [item['post_edit_output'] for item in output_list]
    #     post_edit_outputs = [item for sublist in post_edit_outputs for item in sublist]
    #     gt_outputs = [item['gt_output'] for item in output_list]
    #     gt_outputs = [item for sublist in gt_outputs for item in sublist]
    #     base_outputs = [item['base_output'] for item in output_list]
    #     base_outputs = [item for sublist in base_outputs for item in sublist]
    #     post_base_outputs = [item['post_base_output'] for item in output_list]
    #     post_base_outputs = [item for sublist in post_base_outputs for item in sublist]
    #     # rpr_outputs = [item['rpr_output'] for item in output_list]
    #     # rpr_outputs = [item for sublist in rpr_outputs for item in sublist]
    #     rpr_outputs = None
    #     post_rpr_outputs = [item['post_rpr_output'] for item in output_list]  
    #     post_rpr_outputs = [item for sublist in post_rpr_outputs for item in sublist]

    #     self.evaluate_smi(edit_outputs, gt_outputs, base_outputs, post_edit_outputs, post_base_outputs, rpr_outputs, post_rpr_outputs)

    #     return stats

    def run(self):
        if hasattr(self.config.args, 'wandb') and self.config.args.wandb:
            wandb.init(project="moledit", config=self.config)
            wandb.run.name = self.config.model_name
        else:
            wandb.init(mode='disabled')
        averager = RunningStatAverager("train")
        stopper = EarlyStopper(
            self.config.early_stop_patience, self.config.early_stop_key
        )
        self.global_iter = 0

        assert self.config.max_epochs is not None or self.config.max_iters is not None
        # if self.config.max_epochs is not None:
        #     if self.config.max_iters is not None:
        #         self.config.max_iters = min(self.config.max_iters, self.config.max_epochs * len(self.train_set))
        #     else:
        #         self.config.max_iters = self.config.max_epochs * len(self.train_set)
        #     LOG.info(f'MAX EPOCH: {self.config.max_epochs}, set max iters to {self.config.max_iters}')
        
        # self.epoches = round(float(self.config.max_iters) / (len(self.train_set) / self.config.batch_size))
        self.epochs = self.config.max_epochs
        if self.epochs < 1:
            self.epochs = 1
        self.global_iter = 0
        should_stop = False
        n_edits_batch = []

        ###### Pretrain Segmentor ######f
        LOG.info("Pretrain Segmentor")
        self.segmentor = Segmentor(self.config).to(self.config.args.device)
        try:
            self.segmentor.load_state_dict(self.original_segmentor.state_dict())
        except:
            self.OptimizerClass = getattr(torch.optim, self.config.opt)
            self.opt = self.OptimizerClass(self.segmentor.parameters(), lr=1e-3, weight_decay=1e-5)

            for epoch in range(0):
                total_loss = 0
                for i, batch in tqdm(enumerate(self.pretrain_loader)):
                    embedding = self.original_model.get_embedding(batch['edit_inner']).detach()
                    pred = self.segmentor(embedding)
                    gts = batch['edit_inner']['text']['seg_ids']
                    loss = binary_segmentation_loss(pred, gts)
                    loss.backward()
                    self.opt.step()
                    self.opt.zero_grad()
                    total_loss += loss.item()
            # save state dict
                total_loss /= len(self.train_loader)
                LOG.info(f"Epoch {epoch}, loss: {total_loss}")
            self.pretrain_loader = None  # Dereference pretrain_loader
            torch.cuda.empty_cache()
            torch.save(self.segmentor.state_dict(), f'{self.config.model_name}_segmentor.pt')
        self.segmentor.eval()
        
        
        ###### Editing ######
        for epoch in range(1):
            if should_stop:
                break
            # batch loop
            output_list = []
            for i, batch in tqdm(enumerate(self.val_loader)):
                # batch['edit_inner']['text']['seg_ids'] = get_segment_ids(self.segmentor, self.original_model, batch['edit_inner'])
                # batch['loc']['text']['seg_ids'] = get_segment_ids(self.segmentor, self.original_model, batch['loc'])
                # batch['rpr']['text']['seg_ids'] = get_segment_ids(self.segmentor, self.original_model, batch['rpr'])
                self.model = copy.deepcopy(self.original_model)
                # self.model = torch.compile(self.model)
                # define the grad from the lora, which layer has the lora?
                for n, p in self.model.named_parameters():
                    if self.config.args.edit_module == 'all':
                        if not ("lora" in n):
                            p.requires_grad = False
                        else:
                            p.requires_grad = True
                    elif self.config.args.edit_module == 'encoder':
                        if not ("lora" in n) or "generate_model" in n:
                            p.requires_grad = False
                        else:
                            p.requires_grad = True
                    elif self.config.args.edit_module == 'decoder':
                        if not ("lora" in n) or not "generate_model" in n:
                            p.requires_grad = False
                        else:
                            p.requires_grad = True
                # def print_modules_with_grad(model):
                #     print("Modules with Gradients Enabled:")
                #     print("-" * 40)
                #     for name, param in model.named_parameters():
                #         if param.requires_grad:
                #             print(name)
                # print_modules_with_grad(self.model)
                # pdb.set_trace()
                # optimizer renew
                if not self.config.eval_only:
                    self.OptimizerClass = getattr(torch.optim, self.config.opt)
                    LOG.info(f"Building optimizer {self.OptimizerClass} with lr {self.config.lr} for batch {i}")
                    self.opt = self.OptimizerClass([p for p in self.model.parameters() if p.requires_grad], lr=self.config.lr)
                    # t5 conditional model change, so we have allow missing dicts, but also only train those parts, keep other disabled
                self.embedding_memory = [] # each batch has a embedding memory
                self.should_stop = False
                for batch_iter in tqdm(range(self.config.max_epochs)):
                # add the embedding for memory
                    if batch_iter == 0:
                        self.embedding_memory = self.expertise_embedding(self.original_model.get_embedding(batch['edit_inner']), batch['edit_inner']['text']['seg_ids']) # 如果我要修改两层的话，我就在最前面一层判断
                    self.global_iter += 1
                    # train step
                    if not self.config.eval_only:
                        if batch_iter == self.config.max_epochs - 1: ## have to change to log last iter when not debugging
                            log_output = True
                            # self.config.cfg['moe_save_flag'] = True
                            # self.config.cfg['sample_id'] = i
                            self.switches[0] = i
                        else:
                            # self.config.cfg['moe_save_flag'] = False
                            self.switches[0] = -1
                            log_output = False
                        train_info, output_dict = self.train_step(batch, log_output=log_output) # fine-tune step, do not need switches
                        averager.add(train_info)
                        if log_output:
                            output_list.append(output_dict)

                        if self.global_iter % self.config.log_interval == 0:
                            avg_info = averager.average()
                            averager.reset()
                            self.echo(self.global_iter, avg_info)
                    
                    if self.should_stop and batch_iter >= self.config.max_epochs:
                        # LOG.info(
                        #     f"No decrease in {self.config.early_stop_key} for {self.config.early_stop_patience} steps"
                        # )
                        break

                    
                #### eval step                  
                # val_info = self.validate(steps=self.config.val_steps)
                # # output info
                # self.echo(self.global_iter, val_info)
                # save state and early stop
                self.save_state(train_info)  # New best
                
                
                ### if debug, inner loop metric, if not, then metric on all batches
                ### prossess output_list, and generate evaluate info
                edit_outputs = None
                post_edit_outputs = [item['post_edit_output'] for item in output_list]
                post_edit_outputs = [item for sublist in post_edit_outputs for item in sublist]
                gt_outputs = [item['gt_output'] for item in output_list]
                gt_outputs = [item for sublist in gt_outputs for item in sublist]
                base_outputs = [item['base_output'] for item in output_list]
                base_outputs = [item for sublist in base_outputs for item in sublist]
                post_base_outputs = [item['post_base_output'] for item in output_list]
                post_base_outputs = [item for sublist in post_base_outputs for item in sublist]
                rpr_outputs = None
                post_rpr_outputs = [item['post_rpr_output'] for item in output_list]  
                post_rpr_outputs = [item for sublist in post_rpr_outputs for item in sublist]

                train_info = self.evaluate_smi(edit_outputs, gt_outputs, base_outputs, post_edit_outputs, post_base_outputs, rpr_outputs, post_rpr_outputs)
        
        if not self.config.eval_only:
            LOG.info(f"Training complete after {self.global_iter+1} steps.")
        if not self.config.final_eval:
            return

        # ### final evaluation # we don't need final evaluation since trainset is testset
        # if not self.config.eval_only:
        #     if (not self.config.debug) or self.config.save:
        #         # loal model from best checkpoint
        #         if self.config.model_parallel:
        #             archive = torch.load(self.save_path)
        #             LOG.info(
        #                 f"Loading best model from step {archive['step']}, elapsed time {archive['elapsed_time']}"
        #             )
        #             self.model.load_state_dict(archive["model"])
        #         else:
        #             archive = torch.load(self.save_path, map_location="cpu")
        #             LOG.info(
        #                 f"Loading best model from step {archive['step']}, elapsed time {archive['elapsed_time']}"
        #             )
        #             self.model.to("cpu")
        #             self.model.load_state_dict(archive["model"])
        #             self.model.to(self.config.device)
        
        # # final evaluation
        # val_steps = self.config.val_steps if self.config.debug else None
        # val_info = self.validate(log=True, steps=val_steps)
        # self.echo(self.global_iter, val_info, pretty=True)

        if self.config.results_dir is not None:
            results_path = f"{self.config.results_dir}/results.json"
        else:
            results_path = f"{os.getcwd()}/results.json"

        with open(results_path, "w") as f:
            json.dump(
                {"results": train_info}, f
            )
            LOG.info("Wrote results to:")
            LOG.info(results_path)
    
    def expertise_embedding(self, embeddings, seg_ids=None, retain_shape=False):
        batch_size, seq_length, embedding_size = embeddings.shape
        aggregated_embeddings = []

        if self.config.args.switch_type == "Origin":
            aggregated_embeddings = embeddings.mean(dim=1)
            return aggregated_embeddings
        
        if retain_shape == False:
            for batch_idx in range(batch_size):
                batch_emb = embeddings[batch_idx]  # [seq_length, embedding_size]
                batch_seg = seg_ids[batch_idx]  # [seq_length]
                
                for seg_id in torch.unique(batch_seg):
                    if seg_id == -1:  # Ignore padding
                        continue

                    mask = batch_seg == seg_id  # Select tokens belonging to this segment
                    segment_embedding = batch_emb[mask].mean(dim=0)  # Mean pooling
                    aggregated_embeddings.append(segment_embedding)

            # Stack all segment embeddings into one tensor [num_total_segments, embedding_size]
            return torch.stack(aggregated_embeddings)
        else:
            for batch_idx in range(batch_size):
                batch_emb = embeddings[batch_idx]  # [seq_length, embedding_size]
                batch_seg = seg_ids[batch_idx]  # [seq_length]

                each_list = []
                
                for seg_id in torch.unique(batch_seg):
                    if seg_id == -1:  # Ignore padding
                        continue

                    mask = batch_seg == seg_id  # Select tokens belonging to this segment
                    segment_embedding = batch_emb[mask].mean(dim=0)  # Mean pooling
                    each_list.append(segment_embedding)
                aggregated_embeddings.append(torch.stack(each_list))

            # Stack all segment embeddings into one tensor [num_total_segments, embedding_size]
            return aggregated_embeddings