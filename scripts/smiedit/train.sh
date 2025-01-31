#!/bin/bash
MODE="train"
MODEL="momu"
DEVICE=$1
EPOCHS=40
WANDB=${2:-"False"}

mkdir ./ckpts/finetune_ckpts/smiedit/${MODEL}

python open_biomed/tasks/edit_task/smiedit.py \
--device ${DEVICE} \
--config_path ./configs/smiedit/${MODEL}-molt5_moledit.json \
--dataset chebi-20 \
--dataset_path ./datasets/moledit/Wrong2Correct/smiles  \
--output_path ./ckpts/finetune_ckpts/text2smi/${MODEL}/checkpoint.pth \
--caption_save_path ./tmps/smiedit/${MODEL}-captions.txt \
--mode ${MODE} \
--epochs ${EPOCHS} \
--num_workers 1 \
--val_batch_size 2 \
--lr 1e-4 \
--logging_steps 300 \
--patience 200 \
--wandb ${WANDB} \
--text2mol_bert_path ./ckpts/text_ckpts/scibert_scivocab_uncased/ \
--text2mol_data_path ./assets/molcap/text2mol/ \
--text2mol_ckpt_path ./ckpts/fusion_ckpts/text2mol/test_outputfinal_weights.320.pt