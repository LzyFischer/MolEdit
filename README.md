# The New Project

## Deadline
- 12.16: implement molecule generation
- 12.17: implement our method
- 12.18: another edit method: Knowledge Editor
- 12.19: another molecule language model
- 12.20: experiment planning, optimization
- 12.21: optimization, begin experiments
- 12.25: experiments done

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
