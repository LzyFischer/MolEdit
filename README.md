# MolEdit

## Deadline
- 12.30: Idea Formulation
- 12.31: Idea Implementation (coding)
- 1.1: Idea Implementation (in a pipeline), beging exp
- 1.2: Idea got unpar performance
- 1.3: exp
- 1.4: exp
- 1.5: finish exp
- 1.6 - 1.9: finish writing


## File Structure
```js
- assets: some auxiliary data
- ckpts: checkpoints
- datasets: store the datasets
- configs: configs of datasets and molecule language models
   - capedit: edit of caption generation
   - smiedit: edit of smiles generation
- datasets:
   - moledit:
      - wrong2correct:
         - caption: train.json / test.json
         - smiles: train.json / test.json
- hparams:
   - MEND: momu.yaml, molfm.yaml
   - FT: momu.yaml, molfm.yaml
   - SERAC: momu.yaml, molfm.yaml (not implemented so far)
- open_biomed: the code of openbiomed
   - easyeditor: the code of model editor
      - dataset: loading data (capedit_dataset.py, smiedit_dataset.py)
      - trainer: 
         - algs: the editing models (MEND.py, SERAC.py)
         - training_hparams: the corresponding hyparam loading python files
         - BaseTrainerCap.py: loading models, datasets, training pipelines of caption generation
         - BaseTrainerSmi.py: that of smiles generation
   - feature: featurize the inputs
   - models: 
      - edit: 
         - multimodal_trainer.py: including edit steps for caption generation
         - smiedit_trainer.py: including edit steps for smiles generation
      - task_model:
         - molcap_model.py: the model wrapper for caption generation model
         - text2smi_model.py: the model wrapper for smiles generation model
   - tasks: the main.py for different tasks
      - edit_task:
         - capedit.py
         - smiedit.py
- scripts: 
   - multimodal:
      - capedit: train.sh eval.sh
      - smiedit: train.sh eval.sh
```


## Reproducity
### Requirements
```python
torch 
torch-geometric
rdkit
transformers
SentencePiece
pandas
scanpy
einops
local_attention
higher
omegaconf
datasets
einops
tqdm
openai
peft
zhipuai
timm
```

<!-- ### Reproduce **MEND on MoMu** -->


### Scripts
Download the ckpts for the base model first in https://myuva-my.sharepoint.com/:u:/g/personal/vjd5zr_virginia_edu/EbKuFgWc3ktHmMw-Gf_oBHsByWS7qAQi39JEQoN0Q1GwMw?e=DLwRlU.
1. **Train SmiEditing (Text2Smi)**
```bash
bash scripts/multimodal/smiedit/train.sh cuda:0
```
2. **Train CapEditing (Mol2Text)**
```bash
bash scripts/multimodal/capedit/train.sh cuda:0
```

## FAQ
1. **How to manage the configs?**
   1. `self.config`
   for training hyper params setting, such as logging interval, lr, device.
   2. `self.config.cfg`
   for model parameter setting
   3. `self.config.args`
   not fully utilized right now, mostly for path definition, and device
```python
self.config -> from easy editing hparams
self.config.cfg -> from openbiomed configs
self.config.args -> from argparse/scripts
```

1. **Where to modify the SERAC model?**
```
./OpenBioMed/open_biomed/easyeditor/trainer/algs/SERAC.py
```

1. **What is the debugging flow?**
```python
Scripts -> Task -> Task Model -> trainer -> BaseTrainer -> Editing Alg (Model/Training Flow)
Scripts -> Task -> Dataset (Dataset Flow)
```
## Note
### Here are three configs passing methods
```python
self.config -> from easy editing hparams
self.config.cfg -> from openbiomed configs
self.config.args -> from argparsing
```
#### 1. self.config
mostly for training hyper params setting, such as logging interval, and lr. Also contain device
#### 2. self.config.cfg
mostly for model parameter setting
#### 3. self.config.args
not fully utilized right now, mostly for path definition, and device


## TODO
**Patrick:** Implement **SERAC** for **momu**. We can reference this website: https://github.com/zjunlp/EasyEdit/blob/main/easyeditor/trainer/algs/SERAC.py for original SERAC implementation, and <ins>./OpenBioMed/open_biomed/easyeditor/trainer/algs/MEND.py</ins> for adaption reference.