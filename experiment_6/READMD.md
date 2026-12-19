# 实验六 基于 Inception‑v3 的 Fashion‑MNIST 图像分类迁移学习实验

## 一、实验目的
本次实验基于 Inception-v3 官方架构与预训练权重，在 Fashion-MNIST 数据集上完成图像分类任务，旨在理解 Inception 网络的结构与迁移学习的基本原理，并通过实际训练加深对迁移学习相关理论的认识，进一步理解迁移学习的理论知识及其在图像分类任务中的应用。

## 二、实验内容
1. 导入相关库，设置随机种子与计算设备。
```python
import random
import numpy as np
import torch

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
## 三、实验环境
- 操作系统：【Windows / Linux，按实际填写】
- Python：【版本】
- PyTorch、torchvision
- Jupyter Notebook
- 计算设备：【CPU / NVIDIA GPU】

## 四、实验原理
### 4.1 迁移学习
迁移学习是将在大规模数据集上训练得到的模型参数，迁移到当前任务中继续使用。Inception‑v3 已在 ImageNet 上学习到较为通用的边缘、纹理、形状等视觉特征，因此在 Fashion‑MNIST 服饰分类任务中，不需要完全从零开始训练。

本实验使用 torchvision 提供的 Inception‑v3 预训练权重，将网络最后的分类层替换为输出 10 个类别的全连接层，以对应 Fashion‑MNIST 的十类服饰。

### 4.2 数据与预处理
Fashion‑MNIST 为 28×28 的灰度图像，共 10 类。由于 Inception‑v3 的输入要求为 299×299，实验中将图像缩放至 299×299，并将单通道灰度图复制为三通道，以适配预训练模型。

数据按固定随机方式抽取训练集与测试集，基础实验与延伸实验复用同一批数据，尽量保证对比公平。

### 4.3 全量微调
全量微调是在加载预训练权重后，对网络全部参数进行更新。实验中替换最后的 fc 层，并将模型参数全部交给优化器训练，学习率设置为 1e‑4，使预训练特征逐步适配服饰分类任务。

### 4.4 特征提取模式（仅训练分类头）
特征提取模式是将 Inception‑v3 主干网络参数固定，使其只负责提取图片特征，不更新主干卷积权重；仅训练新替换的分类全连接层。该方式反向传播计算量更小，训练速度更快，但主干特征不能针对本任务充分调整。

### 4.5 随机性控制
实验通过设置随机种子尽量抑制 Python、NumPy、PyTorch 及 CUDA 中的随机行为，降低 Dropout、GPU 算子等带来的结果波动。受 cuDNN 非确定算法影响，重复运行仍可能出现极小数值差异，但一般不会改变整体趋势。

## 五、实验内容与步骤
1. 导入相关库，设置随机种子与计算设备。
2. 加载 Fashion‑MNIST 数据集，完成灰度图转三通道、缩放至 299×299 及归一化处理。
3. 按固定随机方式抽取训练样本与测试样本，构建 DataLoader。
4. 加载 Inception‑v3 预训练权重，将最后的 fc 层替换为 10 类输出。
5. 使用交叉熵损失函数与 Adam 优化器，学习率为 1e‑4，训练 10 个 epoch。
6. 每个 epoch 结束后在测试集上评估，记录 Test Loss 与 Test Accuracy。
7. 绘制全量微调的损失、准确率曲线，保存为 `res/basic_loss_acc.png`。
8. 在不重启内核、保留基础实验结果的情况下，新增单元格完成特征提取模式（仅训练分类头）实验。
9. 将两种模式的 Test Loss、Test Accuracy 绘制在同一张图中，保存为 `res/compare_full_vs_feature.png`。

> 训练时兼容 Inception‑v3 的辅助输出：
>
> ```python
> out = model(x)
> logits = out.logits if hasattr(out, "logits") else out
> ```

## 六、实验结果与分析
### 6.1 全量微调结果
经过 10 轮训练，全量微调的 Test Loss 总体由【约__】变化至【约__】，Test Accuracy 总体由【约__】变化至【约__】。曲线整体呈改善趋势，但训练过程中仍存在一定波动，在 10 轮结束时尚未达到完全平稳收敛的状态。

![全量微调损失与准确率曲线](res/basic_loss_acc.png)

### 6.2 两种迁移学习方式对比
全量微调模式会更新整个网络，能够让预训练特征进一步适配 Fashion‑MNIST，通常最终分类效果更好，但单轮训练耗时更长。

特征提取模式（仅训练分类头）固定主干参数，只训练最后的分类层，训练速度更快、显存压力更小；由于主干特征没有针对服饰数据充分调整，其 Test Loss 通常相对更高，Test Accuracy 相对更低。

![全量微调与特征提取模式对比](res/compare_full_vs_feature.png)

从对比曲线可以看出：【这里按你真实图写：哪条曲线更平滑、谁的最终准确率更高、是否出现交叉或反弹】。因此，两种方式的差异主要体现在分类效果、训练耗时与计算资源消耗之间的权衡。

## 七、实验中遇到的问题及解决方法
1. `torchsummary` 相关报错：注释其导入与模型结构打印代码，或在当前内核安装后重启。
2. `'Tensor' object has no attribute 'logits'`：不直接把模型输出当作张量，而是通过 `out.logits if hasattr(out, "logits") else out` 兼容辅助输出结构。
3. 绘图格式 `'r-o'` 报错：改为正确格式 `'ro-'`。
4. 执行过程中打断后，内核可能仍处于忙状态：通过中断或重启恢复；重启后内存中的训练结果会丢失，需要按顺序重新运行。
5. 图片保存：使用 `plt.savefig()` 放在 `plt.show()` 之前，将图片保存到 `res` 文件夹。

## 八、实验小结
本次实验完成了 Inception‑v3 在 Fashion‑MNIST 上的迁移学习。通过全量微调，我进一步理解了预训练模型如何适配新的图像分类任务；通过与特征提取模式（仅训练分类头）对比，也直观认识到更新全部参数与只训练分类头在效果和效率上的区别。

实验过程中，我对输入尺寸、分类层替换、辅助输出处理、曲线绘制和结果保存有了更具体的掌握。后续可以从训练轮数、学习率等方面继续观察模型的收敛情况。

## 九、参考资料
- PyTorch / torchvision 官方文档
- Inception‑v3 相关论文
- 课程实验指导书与老师提供的参考案例
