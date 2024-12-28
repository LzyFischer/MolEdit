#!/bin/bash
MODE="train"
MODEL="momu"
DEVICE=$1
EPOCHS=100

mkdir ./ckpts/finetune_ckpts/smiedit/${MODEL}
# cd /project/uvadm/zhenyu/project/OpenBioMed

python open_biomed/tasks/edit_task/smiedit.py \
--device ${DEVICE} \
--config_path ./configs/smiedit/${MODEL}-molt5_mendr.json \
--dataset chebi-20 \
--dataset_path ./datasets/moledit/locality_molecules_smi.json \
--output_path ./ckpts/finetune_ckpts/text2smi_old/checkpoint_193.pth \
--caption_save_path ./tmps/smiedit/${MODEL}-captions.txt \
--mode ${MODE} \
--epochs ${EPOCHS} \
--num_workers 1 \
--batch_size 2 \
--logging_steps 300 \
--patience 200 \
--text2mol_bert_path ./ckpts/text_ckpts/scibert_scivocab_uncased/ \
--text2mol_data_path ./assets/molcap/text2mol/ \
--text2mol_ckpt_path ./ckpts/fusion_ckpts/text2mol/test_outputfinal_weights.320.pt