#!/bin/bash
MODE="train"
DEVICE=$1
MODEL=${2:-"molfm"}
ALG=${3:-"moledit"}
SEED=${4:-0}
CEDIT=${5:-1.0}
LR=${6:-1e-4}
EDIT_MODULE=${7:-"all"}
MOE_LORA=${8:-"True"}
SWITCH_TYPE=${9:-"Expertise"}
EXPERTISE=${10:-"all"}
WANDB=False
EPOCHS=30

mkdir ./ckpts/finetune_ckpts/capedit/${MODEL}

LOG_FILE="./logs/cap/${MODEL}/${EDIT_MODULE}_${ALG}_${SEED}_${CEDIT}_${LR}_${EXPERTISE}_${MOE_LORA}_${SWITCH_TYPE}_$(date +'%m%d').log"
mkdir -p ./logs

python open_biomed/tasks/edit_task/capedit.py \
--seed ${SEED} \
--device ${DEVICE} \
--config_path ./configs/capedit/${MODEL}-molt5_${ALG}.json \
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
--lr ${LR} \
--cedit ${CEDIT} \
--expertise ${EXPERTISE} \
--moe_lora ${MOE_LORA} \
--switch_type ${SWITCH_TYPE} \
--edit_module ${EDIT_MODULE} \
--text2mol_bert_path ./ckpts/text_ckpts/scibert_scivocab_uncased/ \
--text2mol_data_path ./assets/molcap/text2mol/ \
--text2mol_ckpt_path ./ckpts/fusion_ckpts/text2mol/test_outputfinal_weights.320.pt 
# > "${LOG_FILE}" 2>&1