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