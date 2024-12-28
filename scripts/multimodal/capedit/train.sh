#!/bin/bash
MODE="train"
MODEL="molfm"
DEVICE=$1
EPOCHS=100

mkdir ./ckpts/finetune_ckpts/capedit/${MODEL}
# cd /project/uvadm/zhenyu/project/OpenBioMed

python open_biomed/tasks/edit_task/capedit.py \
--device ${DEVICE} \
--config_path ./configs/capedit/${MODEL}-molt5_mend.json \
--dataset chebi-20 \
--dataset_path ./datasets/moledit/Wrong2Correct/caption \
--output_path ./ckpts/finetune_ckpts/molcap/${MODEL}/checkpoint_99.pth \
--caption_save_path ./tmps/capedit/${MODEL}-captions.txt \
--mode ${MODE} \
--epochs ${EPOCHS} \
--num_workers 1 \
--batch_size 16 \
--logging_steps 300 \
--patience 200 \
--text2mol_bert_path ./ckpts/text_ckpts/scibert_scivocab_uncased/ \
--text2mol_data_path ./assets/molcap/text2mol/ \
--text2mol_ckpt_path ./ckpts/fusion_ckpts/text2mol/test_outputfinal_weights.320.pt