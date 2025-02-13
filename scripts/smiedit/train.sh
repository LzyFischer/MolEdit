#!/bin/bash
MODE="train"
DEVICE=$1
MODEL=${2:-"molfm"}
ALG=${3:-"ft"}
SEED=${4:-0}
CEDIT=${5:-0.1}
LR=${6:-1e-4}
EDIT_MODULE=${7:-"all"}
MOE_LORA=${8:-"True"}
SWITCH_TYPE=${9:-"Expertise"}
WANDB=False
EPOCHS=50


mkdir ./ckpts/finetune_ckpts/smiedit/${MODEL}

LOG_FILE="./logs/smi/${MODEL}/${EDIT_MODULE}_${ALG}_${SEED}_${CEDIT}_${LR}_${MOE_LORA}_${SWITCH_TYPE}_$(date +'%m%d').log"
mkdir -p ./logs

python open_biomed/tasks/edit_task/smiedit.py \
--seed ${SEED} \
--device ${DEVICE} \
--config_path ./configs/smiedit/${MODEL}-molt5_${ALG}.json \
--dataset chebi-20 \
--dataset_path ./datasets/moledit/Wrong2Correct/smiles  \
--output_path ./ckpts/finetune_ckpts/text2smi/${MODEL}/checkpoint.pth \
--caption_save_path ./tmps/smiedit/${MODEL}-captions.txt \
--mode ${MODE} \
--epochs ${EPOCHS} \
--num_workers 1 \
--batch_size 1 \
--val_batch_size 1 \
--lr ${LR} \
--cedit ${CEDIT} \
--edit_module ${EDIT_MODULE} \
--logging_steps 300 \
--patience 200 \
--wandb ${WANDB} \
--moe_lora ${MOE_LORA} \
--switch_type ${SWITCH_TYPE} \
--text2mol_bert_path ./ckpts/text_ckpts/scibert_scivocab_uncased/ \
--text2mol_data_path ./assets/molcap/text2mol/ \
--text2mol_ckpt_path ./ckpts/fusion_ckpts/text2mol/test_outputfinal_weights.320.pt 
# > "${LOG_FILE}" 2>&1