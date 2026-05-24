# reward

# 训练参数

@west/bin/grpo_train.py
@west/trainer/grpo_trainer.py

训练进度，按照steps。
```
997/1000
998/1000
999/1000
1000/1000
```

GRPOTrainer是继承自Transformer的Trainer基类。

## 常规训练控制

- **max_steps**: 训练的最大步数。默认 1000。限定了总的训练量上限。
- epoch

注意：**如果给的GPU数目变多，其实总的训练量会变多**，因为每一步会处理更多的数据。

## GRPO独有的（不属于Trainer基类）
- num

## 训练日志类

- save_steps： 每隔多少步保存一次模型检查点。默认 100。