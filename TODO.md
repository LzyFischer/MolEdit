# 2.9 TODO
1. plan
   1. 修改完introduction / benchmark / method
   2. ablation study
   3. appendix：smiles, caption
   4. dataset illustration
   5. output illustration
   6. 实验部分写


# 2.8 TODO
1. 可能原因
   1. 默认是打开开关的 （base）
   2. 效果不好，初始化？



# 2.6 TODO
1. main exp
   1. smi
      1. mend 1e-5 momu molfm
      2. moledit 1e-4 momu molfm (10:1)
      3. ft 1e-4 momu molfm 0.1
   2. 



# 2.5
## Think
1. useful: threshold / cedit / lr (bad) / batch_size
2. threshold 很高应该也没有影响到edit的效果
3. switch没写错
4. 




# 1.31 
## Think
1. batch_size 不一致，但是即使loss很小了，但是效果还是不好



# 1.30
## Think
1. 没有grad的可能原因
   1. switches 没有打开，只有lora的问题，所以和输入没有关系


# 1.29 
## Think
1. 把表戴上，所以就能更加精准的把控时间
2. 现在nan的问题解决了，为什么会发生呢？为什么之前的效果没问题呢？



# 1.28
## Think
1. 数据量很少都有问题，那么更少呢？就只有几个的话
2. 观察：很长时间之后才能有效果上的提升，只有一个数据点在训练20个epoch才能有明显的效果
3. 方法idea
   1. 改变超参数：cedit，batch_size, lr, 修改的weights，lr_lr, local_nn, MEND, 
4. lr在basetrainercap里面是config。lr，但是在MEND里面是lr_lr和edit_lr
5. nan的原因
   1. explode grad，是哪一个造成的？MoE，训练部分？
   2. lora


# 1.27
## Think
1. 1e-4 不稳定，lr会导致一部分影响 -》 但是最好的lr不能有一个效果
2. 是dataset数据量的问题吗？



# 1.25
## Think
1. lr too small, different model has different lr?
2. 为什么效果这么差？
   1. 可能不是MEND的问题，是capedit写错了，是不是cap的model的问题
      1. MEND在smile edit非常正常

# 1.24
## Modify
1. train_loader shuffle
2. save state of MEND
3. log_output True
## Think
1. possible reason for not performing well
   1. loss calculation wrong
   2. model wrong?
   3. the parameter not good (lr too big, )


# 1.13
## Think
1. possible reason for the low performance
   1. too many fine-tunable modules
   2. LLM inference error
   3. LLM arch error
      1. 多了某一个模块，那个模块初始化随机，导致生成的也随机 -》没有训练的时候结果也挺好的
   4. 模块训练过头了?
   5. target有问题?
   6. caption也有一样的问题吗？如果是的话，那么是模型的问题吗？共用的模块有哪些？
      1. 如果没问题的话，是smi模型特有的问题
   7. 是不是数据的问题
      1. 数据没有问题。label是对的
   8. 是不是用法有问题
   9.  是不是模型修改哪里改错了
   10. 是不是模型调用的问题
   11. lr没有问题
   12. 使用所有的module edit也还是一样的问题
2.  molfm的capedit没有问题
3.  为什么没有梯度？



# 1.22
## TODO
1. unified configs


# 1.17
## Checklist
1. MolFM Cap &#x2713;

## Think
1. how to have unified configs:
   1. batch_size
   2. epochs (max_iter)
   3. learning rate
   4. edit which module 
   5. edit which layer
   6. whether use specific module (for our model)
   7. logging method
注意layer这有没有用到


# 1.16
## Think
1. write something is that ok? I don't know what to do?
2. molecule language model MolFM, on our methods
3. what I need to change? the configs, the language models, the encoder, the decoder, the running process, the memory parts, the data loaders, the training, the evaluation

## TODO
1. the data loader
2. the encoder, embedding getting, graph model, smiles encoding model
3. the decoder part