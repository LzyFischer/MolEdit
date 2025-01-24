import logging
logger = logging.getLogger(__name__)
import torch
from transformers import BertTokenizerFast
from accelerate import Accelerator

from nltk.translate.bleu_score import corpus_bleu
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from copy import deepcopy

from easyeditor.trainer.losses import kl_loc_loss
import wandb
import pdb
from tqdm import tqdm
import numpy as np

from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import AllChem, MACCSkeys
RDLogger.DisableLog('rdApp.*')
from nltk.translate.bleu_score import corpus_bleu
from Levenshtein import distance as lev

from utils import AverageMeter, ToDevice, MolCollator


def evaluate_pair(outputs, gts, name, args):
    output_tokens = []
    gt_tokens = []
    meteor_scores = []
    rouge_scores = []
    text2mol_scores = []
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'])
    tokenizer = BertTokenizerFast.from_pretrained(args.text2mol_bert_path)
    for i in range(len(outputs)):
        output_tokens.append(tokenizer.tokenize(outputs[i], truncation=True, max_length=128, padding='max_length'))
        output_tokens[i] = list(filter(('[PAD]').__ne__, output_tokens[i]))
        output_tokens[i] = list(filter(('[CLS]').__ne__, output_tokens[i]))
        output_tokens[i] = list(filter(('[SEP]').__ne__, output_tokens[i]))

        gt_tokens.append(tokenizer.tokenize(gts[i], truncation=True, max_length=128, padding='max_length'))
        gt_tokens[i] = list(filter(('[PAD]').__ne__, gt_tokens[i]))
        gt_tokens[i] = list(filter(('[CLS]').__ne__, gt_tokens[i]))
        gt_tokens[i] = [list(filter(('[SEP]').__ne__, gt_tokens[i]))]

        meteor_scores.append(meteor_score(gt_tokens[i], output_tokens[i]))
        rouge_scores.append(scorer.score(outputs[i], gts[i]))
    # pdb.set_trace()
    bleu2 = corpus_bleu(gt_tokens, output_tokens, weights=(0.5, 0.5))
    bleu4 = corpus_bleu(gt_tokens, output_tokens, weights=(0.25, 0.25, 0.25, 0.25))

    # logging

    logger.info(f"Training {name} BLEU-2: {bleu2}")
    logger.info(f"Training {name} BLEU-4: {bleu4}")
    logger.info(f"Training {name} METEOR: {np.mean(meteor_scores)}")
    logger.info(f"Training {name} ROUGE-1: {np.mean([rs['rouge1'].fmeasure for rs in rouge_scores])}")
    logger.info(
        f"Training {name} ROUGE-2: {np.mean([rs['rouge2'].fmeasure for rs in rouge_scores])}"
    )
    logger.info(
        f"Training {name} ROUGE-L: {np.mean([rs['rougeL'].fmeasure for rs in rouge_scores])}"
    )
    wandb.log({
        'train':
        {   
            f"{name}_BLEU-2": bleu2,
            f"{name}_BLEU-4": bleu4,
            f"{name}_METEOR": np.mean(meteor_scores),
            f"{name}_ROUGE-1": np.mean(
                [rs["rouge1"].fmeasure for rs in rouge_scores]
            ),
            f"{name}_ROUGE-2": np.mean(
                [rs["rouge2"].fmeasure for rs in rouge_scores]
            ),
            f"{name}_ROUGE-L": np.mean(
                [rs["rougeL"].fmeasure for rs in rouge_scores]
            ),
        }}
    )

def evaluate_cap(edit_outputs, post_edit_outputs, gt_outputs, base_outputs, post_base_outputs, args):
    evaluate_pair(post_edit_outputs, gt_outputs, 'post_edit', args)
    evaluate_pair(base_outputs, post_base_outputs, 'base', args)


def train_molcap(train_loader, model, config, device):
    args = config.args
    requires_grad = []
    for k, v in model.named_parameters():
        if 'attention' in k.lower():
            v.requires_grad = False
        else:
            if config.args.edit_module == 'all': # edit two modules
                if ('10' in k and 'generate_model' in k) or ('4' in k and 'generate_model' not in k):
                    v.requires_grad = True
                else:
                    v.requires_grad = False
            elif config.args.edit_module == 'encoder':
                if '4' in k and 'generate_model' not in k:
                    v.requires_grad = True
                else:
                    v.requires_grad = False
            elif config.args.edit_module == 'decoder':
                if '10' in k and 'generate_model' in k:
                    v.requires_grad = True
                else:
                    v.requires_grad = False
            else:
                raise NotImplementedError

        if v.requires_grad:
            requires_grad.append(k)
    logger.debug("parameters requires grad: %s" % (" ".join(requires_grad)))
    ## here define which parameter to finetune
    ####

    # tokenizer
    from transformers import T5Tokenizer
    T5tokenizer = T5Tokenizer.from_pretrained(config.cfg['network']['text']['model_name_or_path'], max_length=128)

    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)

    running_loss = AverageMeter()
    step = 0
    original_model = deepcopy(model)
    original_model.eval()
    for epoch in range(args.epochs):
        logger.info("========Epoch %d========" % (epoch + 1))
        logger.info("Training...")
        #model.train()

        all_post_edit_outputs = []
        all_base_outputs = []
        all_post_base_outputs = []
        all_gt_outputs = []

        for i, mol in tqdm(enumerate(train_loader)):
            mol = ToDevice(mol, device)
            loss = model(mol['edit_inner']).loss
            if hasattr(config, 'loc') and config.loc is not None and False:
                base_logits = original_model(mol['loc']).logits.detach()
                post_base_logits = model(mol['loc']).logits
                # calculate kl-divergence
                kl_mask = torch.ones(post_base_logits.shape[0], post_base_logits.shape[1]).to(post_base_logits.device)
                kl_div = kl_loc_loss(base_logits, post_base_logits, kl_mask)
                loss = loss + 10 * kl_div
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            sample_freq = 0.01
            if (epoch + 1) % config.log_interval == 0 and i % (1 / sample_freq) == 0 or True: # we don't evaluate during training
                model.eval()
                post_batch_ids = mol["edit_inner"]["text"]["input_ids"]
                base_ids = original_model.decode_ids(mol["loc"], num_beams=1, max_length=128)
                post_edit_ids = model.decode_ids(mol["edit_inner"], num_beams=1, max_length=128)
                post_base_ids = model.decode_ids(mol["loc"], num_beams=1, max_length=128)

                post_edit_outputs = T5tokenizer.batch_decode(post_edit_ids, num_beams=1, skip_special_tokens=True)
                gt_outputs = T5tokenizer.batch_decode(post_batch_ids, num_beams=1, skip_special_tokens=True)
                post_base_outputs = T5tokenizer.batch_decode(post_base_ids, num_beams=1, skip_special_tokens=True)
                base_outputs = T5tokenizer.batch_decode(base_ids, num_beams=1, skip_special_tokens=True)

                all_post_edit_outputs += post_edit_outputs
                all_base_outputs += base_outputs
                all_post_base_outputs += post_base_outputs
                all_gt_outputs += gt_outputs
                all_edit_outputs = None
                evaluate_cap(all_edit_outputs, all_post_edit_outputs, all_gt_outputs, all_base_outputs, all_post_base_outputs, config.args)

            break
            running_loss.update(loss.detach().cpu().item())
            step += 1
            if step % args.logging_steps == 0:
                logger.info("Steps=%d Training Loss=%.4lf" % (step, running_loss.get_average()))
                running_loss.reset()

        if (epoch + 1) % config.log_interval == 0:
            all_edit_outputs = None
            evaluate_cap(all_edit_outputs, all_post_edit_outputs, all_gt_outputs, all_base_outputs, all_post_base_outputs, config.args)
        if (epoch + 1) % 1000 == 0:
            torch.save({'model_state_dict': model.state_dict()}, os.path.join(args.output_path, "checkpoint_" + str(epoch) + ".pth"))
            # print(test_molcap(test_dataset, test_loader, model, args, device))
    
    # evaluate model
    model.eval()
    all_post_edit_outputs = []
    all_base_outputs = []
    all_post_base_outputs = []
    all_gt_outputs = []
    for i, mol in tqdm(enumerate(train_loader)):
        mol = ToDevice(mol, device)
        post_batch_ids = mol["edit_inner"]["text"]["input_ids"]
        base_ids = original_model.decode_ids(mol["loc"], num_beams=1, max_length=128)
        post_edit_ids = model.decode_ids(mol["edit_inner"], num_beams=1, max_length=128)
        post_base_ids = model.decode_ids(mol["loc"], num_beams=1, max_length=128)

        post_edit_outputs = T5tokenizer.batch_decode(post_edit_ids, num_beams=1, skip_special_tokens=True)
        gt_outputs = T5tokenizer.batch_decode(post_batch_ids, num_beams=1, skip_special_tokens=True)
        post_base_outputs = T5tokenizer.batch_decode(post_base_ids, num_beams=1, skip_special_tokens=True)
        base_outputs = T5tokenizer.batch_decode(base_ids, num_beams=1, skip_special_tokens=True)

        all_post_edit_outputs += post_edit_outputs
        all_base_outputs += base_outputs
        all_post_base_outputs += post_base_outputs
        all_gt_outputs += gt_outputs

    all_edit_outputs = None
    evaluate_cap(all_edit_outputs, all_post_edit_outputs, all_gt_outputs, all_base_outputs, all_post_base_outputs, config.args)




def evaluate_pair_smi(outputs, gts, name, args):
    N = len(outputs)
    output_tokens = []
    gt_tokens = []
    levs = []
    maccs_sim, rdk_sim, morgan_sim = [], [], []
    n_bad_mols = 0
    n_exact = 0
    for i in range(N):
        output_tokens.append([c for c in outputs[i]])
        gt_tokens.append([[c for c in gts[i]]])
        try:
            mol_output = Chem.MolFromSmiles(outputs[i].replace("\\\\", ""))
            mol_gt = Chem.MolFromSmiles(gts[i].replace("\\\\", ""))
            if Chem.MolToInchi(mol_output) == Chem.MolToInchi(mol_gt):
                n_exact += 1
            maccs_sim.append(DataStructs.FingerprintSimilarity(MACCSkeys.GenMACCSKeys(mol_output), MACCSkeys.GenMACCSKeys(mol_gt), metric=DataStructs.TanimotoSimilarity))
            rdk_sim.append(DataStructs.FingerprintSimilarity(Chem.RDKFingerprint(mol_output), Chem.RDKFingerprint(mol_gt), metric=DataStructs.TanimotoSimilarity))
            morgan_sim.append(DataStructs.TanimotoSimilarity(AllChem.GetMorganFingerprint(mol_output, 2), AllChem.GetMorganFingerprint(mol_gt, 2)))
        except:
            n_bad_mols += 1
        levs.append(lev(outputs[i], gts[i]))
    bleu = corpus_bleu(gt_tokens, output_tokens)
    
    # logging
    logger.info(f"Training {name} BLEU: {bleu}")
    logger.info(f"Training {name} LEV: {np.mean(levs)}")
    logger.info(f"Training {name} MACCS: {np.mean(maccs_sim)}")
    logger.info(f"Training {name} RDK: {np.mean(rdk_sim)}")
    logger.info(f"Training {name} MORGAN: {np.mean(morgan_sim)}")
    logger.info(f"Training {name} EXACT: {n_exact}")
    logger.info(f"Training {name} BAD: {n_bad_mols}")
    wandb.log(
        {
            "train":
            {   
            f"{name}_BLEU": bleu,
            f"{name}_LEV": np.mean(levs),
            f"{name}_MACCS": np.mean(maccs_sim),
            f"{name}_RDK": np.mean(rdk_sim),
            f"{name}_MORGAN": np.mean(morgan_sim),
            f"{name}_EXACT": n_exact,
            f"{name}_BAD": n_bad_mols,
        }}
    )

def evaluate_smi(edit_outputs, gt_outputs, base_outputs, post_edit_outputs, post_base_outputs, rpr_outputs, post_rpr_outputs, args):
    # self.evaluate_pair(edit_outputs, gt_outputs, 'edit')
    evaluate_pair_smi(post_edit_outputs, gt_outputs, 'post_edit', args)
    evaluate_pair_smi(base_outputs, post_base_outputs, 'base', args)
    # self.evaluate_pair(rpr_outputs, gt_outputs, 'rpr')
    evaluate_pair_smi(post_rpr_outputs, gt_outputs, 'post_rpr', args)



def train_text2smi(train_loader, model, config, device):
    args = config.args
    requires_grad = []
    for k, v in model.named_parameters():
        if '4' in k and 'generate_model' not in k or True:
            v.requires_grad = True
        else:
            v.requires_grad = False
        continue
        if 'attention' in k.lower() or 'layernorm' in k.lower():
            v.requires_grad = False
        else:
            if config.args.edit_module == 'all': # edit two modules
                if '10' in k:
                    v.requires_grad = True
                else:
                    v.requires_grad = False
            elif config.args.edit_module == 'encoder':
                if '10' in k and 'generate_model' not in k:
                    v.requires_grad = True
                else:
                    v.requires_grad = False
            elif config.args.edit_module == 'decoder':
                if '10' in k and 'generate_model' in k:
                    v.requires_grad = True
                else:
                    v.requires_grad = False
            else:
                raise NotImplementedError

        if v.requires_grad:
            requires_grad.append(k)
    logger.debug("parameters requires grad: %s" % (" ".join(requires_grad)))
    ## here define which parameter to finetune
    ####

    # tokenizer
    from transformers import T5Tokenizer
    T5tokenizer = T5Tokenizer.from_pretrained(config.cfg['network']['smiles']['model_name_or_path'], max_length=128)

    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)


    running_loss = AverageMeter()
    step = 0
    original_model = deepcopy(model)
    original_model.eval()
    for epoch in range(args.epochs):
        logger.info("========Epoch %d========" % (epoch + 1))
        logger.info("Training...")

        all_post_edit_outputs = []
        all_base_outputs = []
        all_post_base_outputs = []
        all_gt_outputs = []
        all_post_rpr_outputs = []
        total_loss = 0

        for i, mol in tqdm(enumerate(train_loader)):
            model.train()
            mol = ToDevice(mol, device)
            loss = model(mol['edit_inner']).loss
            total_loss += loss.detach().cpu().item()
            if hasattr(config, 'loc') and config.loc is not None:
                base_logits = original_model(mol['loc']).logits.detach()
                post_base_logits = model(mol['loc']).logits
                # calculate kl-divergence
                kl_mask = torch.ones(post_base_logits.shape[0], post_base_logits.shape[1]).to(post_base_logits.device)
                # kl_div = kl_loc_loss(base_logits, post_base_logits, kl_mask)
                # loss = loss + kl_div
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            

            sample_freq = 0.01
            with torch.no_grad():
                if (epoch + 1) % config.log_interval == 0 or (i == len(train_loader) - 1) or True:
                    model.eval()
                    post_batch_ids = mol["edit_inner"]["structure"]["input_ids"]
                    base_ids = original_model.decode_ids(mol["loc"], num_beams=1, max_length=128)
                    post_edit_ids = model.decode_ids(mol["edit_inner"], num_beams=1, max_length=128)
                    post_base_ids = model.decode_ids(mol["loc"], num_beams=1, max_length=128)
                    post_rpr_ids = model.decode_ids(mol['rpr'], num_beams=1, max_length=128)
                
                    post_edit_outputs = T5tokenizer.batch_decode(post_edit_ids, num_beams=1, skip_special_tokens=True)
                    gt_outputs = T5tokenizer.batch_decode(post_batch_ids, num_beams=1, skip_special_tokens=True)
                    post_base_outputs = T5tokenizer.batch_decode(post_base_ids, num_beams=1, skip_special_tokens=True)
                    base_outputs = T5tokenizer.batch_decode(base_ids, num_beams=1, skip_special_tokens=True)
                    post_rpr_outputs = T5tokenizer.batch_decode(post_rpr_ids, skip_special_tokens=True)

                    all_post_edit_outputs += post_edit_outputs
                    all_base_outputs += base_outputs
                    all_post_base_outputs += post_base_outputs
                    all_gt_outputs += gt_outputs
                    all_post_rpr_outputs += post_rpr_outputs
                    all_edit_outputs = None
                    all_rpr_outputs = None
                    pdb.set_trace()
                    evaluate_smi(all_edit_outputs, all_gt_outputs, all_base_outputs, all_post_edit_outputs, all_post_base_outputs, all_rpr_outputs, all_post_rpr_outputs, config.args)
            
            break
            running_loss.update(loss.detach().cpu().item())
            step += 1
            # if step % args.logging_steps == 0:
            #     logger.info("Steps=%d Training Loss=%.4lf" % (step, running_loss.get_average()))
            #     running_loss.reset()
        
        total_loss = total_loss / (i + 1)
        logger.info("Training Loss=%.4lf" % (total_loss))

        if (epoch + 1) % config.log_interval == 0 and False:
            all_edit_outputs = None
            all_rpr_outputs = None
            evaluate_smi(all_edit_outputs, all_gt_outputs, all_base_outputs, all_post_edit_outputs, all_post_base_outputs, all_rpr_outputs, all_post_rpr_outputs, config.args)
        if (epoch + 1) % 1000 == 0:
            torch.save({'model_state_dict': model.state_dict()}, os.path.join(args.output_path, "checkpoint_" + str(epoch) + ".pth"))
            # print(test_molcap(test_dataset, test_loader, model, args, device))
    
    # evaluate model
    model.eval()
    original_model.eval()
    all_post_edit_outputs = []
    all_base_outputs = []
    all_post_base_outputs = []
    all_gt_outputs = []
    all_post_rpr_outputs = []
    for i, mol in tqdm(enumerate(train_loader)):
        if i == 2:
            break
        mol = ToDevice(mol, device)
        post_batch_ids = mol["edit_inner"]["structure"]["input_ids"]
        base_ids = original_model.decode_ids(mol["loc"], num_beams=1, max_length=128)
        post_edit_ids = model.decode_ids(mol["edit_inner"], num_beams=1, max_length=128)
        post_base_ids = model.decode_ids(mol["loc"], num_beams=1, max_length=128)
        post_rpr_ids = model.decode_ids(mol['rpr'], num_beams=1, max_length=128)
    

        post_edit_outputs = T5tokenizer.batch_decode(post_edit_ids, num_beams=1, skip_special_tokens=True)
        gt_outputs = T5tokenizer.batch_decode(post_batch_ids, num_beams=1, skip_special_tokens=True)
        post_base_outputs = T5tokenizer.batch_decode(post_base_ids, num_beams=1, skip_special_tokens=True)
        base_outputs = T5tokenizer.batch_decode(base_ids, num_beams=1, skip_special_tokens=True)
        post_rpr_outputs = T5tokenizer.batch_decode(post_rpr_ids, skip_special_tokens=True)

        all_post_edit_outputs += post_edit_outputs
        all_base_outputs += base_outputs
        all_post_base_outputs += post_base_outputs
        all_gt_outputs += gt_outputs
        all_post_rpr_outputs += post_rpr_outputs

    all_edit_outputs = None
    all_rpr_outputs = None
    evaluate_smi(all_edit_outputs, all_gt_outputs, all_base_outputs, all_post_edit_outputs, all_post_base_outputs, all_rpr_outputs, all_post_rpr_outputs, config.args)