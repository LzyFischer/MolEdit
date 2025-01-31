#!/bin/bash
MODE="train"
MODEL="momu"
DEVICE=$1
EPOCHS=30
WANDB=${2:-"False"}

mkdir ./ckpts/finetune_ckpts/capedit/${MODEL}

LOG_FILE="./logs/capedit_${MODEL}_$(date +'%Y%m%d_%H%M%S').log"
mkdir -p ./logs

python open_biomed/tasks/edit_task/capedit.py \
--device ${DEVICE} \
--config_path ./configs/capedit/${MODEL}-molt5_mend.json \
--dataset chebi-20 \
--dataset_path ./datasets/moledit/Wrong2Correct/caption \
--output_path ./ckpts/finetune_ckpts/molcap/${MODEL}/checkpoint.pth \
--caption_save_path ./tmps/capedit/${MODEL}-captions.txt \
--mode ${MODE} \
--epochs ${EPOCHS} \
--num_workers 2 \
--batch_size 2 \
--val_batch_size 2 \
--logging_steps 300 \
--patience 200 \
--wandb ${WANDB} \
--lr 1e-5 \
--text2mol_bert_path ./ckpts/text_ckpts/scibert_scivocab_uncased/ \
--text2mol_data_path ./assets/molcap/text2mol/ \
--text2mol_ckpt_path ./ckpts/fusion_ckpts/text2mol/test_outputfinal_weights.320.pt > "${LOG_FILE}" 2>&1