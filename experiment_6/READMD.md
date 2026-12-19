# 实验六 基于 Inception‑v3 的 Fashion‑MNIST 图像分类迁移学习实验
人工智能241 202410315030 邓青阳

## 一、实验目的
本次实验基于 Inception-v3 官方架构与预训练权重，在 Fashion-MNIST 数据集上完成图像分类任务，旨在理解 Inception 网络的结构与迁移学习的基本原理，并通过实际训练加深对迁移学习相关理论的认识，进一步理解迁移学习的理论知识及其在图像分类任务中的应用。

## 二、实验内容
### 1. 导入相关库
- `torch`：PyTorch 深度学习框架核心库，提供张量操作与 GPU 加速
- `torch.nn`：PyTorch 的神经网络模块，包含各种层、损失函数和模型定义类
- `torch.optim`：优化算法模块，提供 SGD、Adam 等优化器
- `torch.utils.data`：从原始数据集中按照索引抽取子集，用于减少数据规模，本次实验用它选取 10% 的数据训练和测试
- `torchvision`：PyTorch 的计算机视觉库，提供：
  - `datasets`：官方数据集加载（本次是 Fashion-MNIST）
  - `transforms`：数据预处理工具
  - `models`：官方深度模型（Inception-v3）及预训练权重
- `torchsummary`：用于打印模型结构与每层参数量（若环境不兼容则注释）
- `numpy`：常用数学库，本次用于固定随机种子和生成抽样索引
- `matplotlib.pyplot`：数据可视化库，用于绘制 loss、accuracy 曲线并保存图片
```python
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms, models
from torch.utils.data import Subset, DataLoader
from torchsummary import summary
import numpy as np
import matplotlib.pyplot as plt
import time
```
### 2.设置超参数和设备

- batch_size = 16:设置批量大小参数，每次训练时同时处理16个样本
- device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'):有GPU → 选择GPU加速，无GPU → 选择CPU计算
```
batch_size = 16
# 优先cuda，没有则cpu
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备：{device}")
```

### 3.数据加载
- Inception‑v3 官方模型要求输入图像尺寸为\(299\times299\)，且为三通道图像。但 Fashion‑MNIST 原始样本是\(28\times28\)的单通道灰度图，二者格式不匹配。因此借助`transforms.Compose`组合一系列预处理操作：把图像缩放至 299×299，再将单通道灰度图复制扩展为三通道，最后转为张量，完成数据格式适配，满足模型输入要求。

```
transform = transforms.Compose([
    transforms.Resize(299),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])
```
- 加载 Fashion‑MNIST 原始数据集，加载过程自动绑定上面定义好的预处理流水线，分别得到完整的训练集与测试集对象。
```
train_full = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
test_full = datasets.FashionMNIST('data', train=False, download=True, transform=transform)
```
- 完整数据集样本数量较大，全部参与训练会带来较高的时间开销。为降低训练成本，本实验从完整训练、测试集合中各抽取十分之一的样本参与实验。设置随机种子固定抽样索引，保证后续两组对比实验能够复用完全相同的一批样本，排除数据差异对对比结果带来的干扰。再通过`Subset`按索引切分子集，最后封装进`DataLoader`，设置批次大小，训练集开启打乱，测试集关闭打乱。

```
n = 10
rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_full), len(train_full) // n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full) // n, replace=False)

train_loader = DataLoader(Subset(train_full, train_idx), batch_size=batch_size, shuffle=True, drop_last=True)
test_loader = DataLoader(Subset(test_full, test_idx), batch_size=batch_size, shuffle=False, drop_last=True)
```

- 打印输出子集样本数量，确认抽样后的数据集规模。

```
print(f"训练集样本数:{len(train_set)}，测试集样本数:{len(test_set)}")
```
### 4. 导入官方模型

加载带默认预训练权重的 Inception-v3，将原来的 1000 类全连接层替换为 10 类输出。基础实验采用全量微调，因此优化器传入 `model.parameters()`，所有参数都参与更新；学习率为 `1e-4`，共训练 10 轮。

```
model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)

# 将imagenet1000分类头替换为FashionMNIST 10类
model.fc = nn.Linear(model.fc.in_features, 10)

summary(model, input_size=(3,299,299))

model = model.to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-4)
epochs = 10
```
### 5. 训练与测试

完成 10 轮全量微调和测试。训练时清空梯度、前向传播、计算主输出损失并反向更新；测试时关闭梯度计算，统计平均 Test Loss 和 Test Accuracy，同时记录每轮耗时。

```
accs, losses = [], []

for epoch in range(epochs):
    t0 = time.time()
    model.train()

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        out = model(x)

        # 兼容 InceptionOutputs 和普通 Tensor
        logits = out.logits if hasattr(out, "logits") else out

        loss = F.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()

    # 测试集评估
    model.eval()
    correct, total_loss = 0, 0.0

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)

            out = model(x)
            logits = out.logits if hasattr(out, "logits") else out

            total_loss += F.cross_entropy(logits, y).item()
            correct += (logits.argmax(dim=1) == y).sum().item()

    acc = correct / len(test_loader.dataset)
    avg_loss = total_loss / len(test_loader.dataset)

    accs.append(acc)
    losses.append(avg_loss)

    t1 = time.time()
    print(f'epoch {epoch+1:2d} | loss={avg_loss:.4f}, acc={acc:.4f} | 耗时 {t1-t0:.2f}s')
```
结果如下：
```
epoch  1 | loss=0.9938, acc=0.6800 | 耗时 97.13s
epoch  2 | loss=0.6647, acc=0.7000 | 耗时 95.15s
epoch  3 | loss=0.6139, acc=0.7400 | 耗时 96.25s
epoch  4 | loss=0.5142, acc=0.7800 | 耗时 95.48s
epoch  5 | loss=0.7676, acc=0.7700 | 耗时 94.63s
epoch  6 | loss=0.6461, acc=0.7500 | 耗时 96.39s
epoch  7 | loss=0.8008, acc=0.7000 | 耗时 95.84s
epoch  8 | loss=0.6374, acc=0.7600 | 耗时 100.69s
epoch  9 | loss=0.6757, acc=0.7800 | 耗时 95.05s
epoch 10 | loss=0.6445, acc=0.7800 | 耗时 95.92s
```

### 6. 可视化结果

将 `losses` 和 `accs` 绘制成左右两张图。红色圆点表示 Test Loss，绿色圆点表示 Test Accuracy；图片在 `plt.show()` 前保存到 `res` 文件夹。

```
import os

os.makedirs("res", exist_ok=True)  # res已存在也不会报错

plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.plot(range(1,epochs+1), losses, 'ro-')
plt.xlabel("epoch")
plt.ylabel("test loss")
plt.title("Test Loss")

plt.subplot(1,2,2)
plt.plot(range(1,epochs+1), accs, 'go-')
plt.xlabel("epoch")
plt.ylabel("accuracy")
plt.title("Test Accuracy")

plt.tight_layout()

# 保存到 ex_6/res
plt.savefig("res/basic_loss_acc.png", dpi=300, bbox_inches="tight")
plt.show()
```
![全量微调损失与准确率曲线](../assets/basic_loss_acc.png)
通过这张图可以发现：这里的曲线具有较大波动，这是正常现象，因为在一开始随机选择10%的数据去训练和测试，不会完美的学习训练所有的数据，随着训练次数的增多图像才会逐渐收敛。

### 7. 延伸实验

因为全量微调的耗时比较长，每个epoch大概要一分半到两分钟，所以延伸实验就把主干参数固定下来，后续只替换并训练新的 10 类分类头。通过保持数据集、随机种子、学习率和训练轮数等条件一致，比较“更新整个网络” 和 “只训练分类头” 的测试损失、准确率和单轮耗时。

```
# **特征提取模式（仅训练分类头）**
import time
import random

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)  # 固定随机种子，降低dropout/gpu带来的随机

# 复用已经定义好的：device、train_loader、test_loader、epochs
model_freeze = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)

# 核心：冻结主干全部参数
for param in model_freeze.parameters():
    param.requires_grad = False

# 替换分类头，新fc层默认认可训练
model_freeze.fc = nn.Linear(model_freeze.fc.in_features, 10)
model_freeze = model_freeze.to(device)

# 优化器只更新fc层参数
optimizer_freeze = optim.Adam(model_freeze.fc.parameters(), lr=1e-4)

acc_freeze, loss_freeze = [], []

for epoch in range(epochs):
    t0 = time.time()
    model_freeze.train()

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)

        optimizer_freeze.zero_grad()
        out = model_freeze(x)
        logits = out.logits if hasattr(out, "logits") else out
        loss = F.cross_entropy(logits, y)
        loss.backward()
        optimizer_freeze.step()

    model_freeze.eval()
    correct, total_loss = 0, 0.0

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)

            out = model_freeze(x)
            logits = out.logits if hasattr(out, "logits") else out

            total_loss += F.cross_entropy(logits, y).item()
            correct += (logits.argmax(1) == y).sum().item()

    acc = correct / len(test_loader.dataset)
    avg_loss = total_loss / len(test_loader.dataset)

    acc_freeze.append(acc)
    loss_freeze.append(avg_loss)

    t1 = time.time()
    print(f"epoch {epoch+1:2d} | loss={avg_loss:.4f}, acc={acc:.4f} | time {t1-t0:.2f}s"
```
结果如下：
```
epoch  1 | loss=2.2755, acc=0.1600 | time 39.66s
epoch  2 | loss=2.1673, acc=0.3400 | time 40.04s
epoch  3 | loss=2.0953, acc=0.3300 | time 40.00s
epoch  4 | loss=2.0245, acc=0.4200 | time 39.52s
epoch  5 | loss=1.9667, acc=0.5500 | time 39.82s
epoch  6 | loss=1.9137, acc=0.5400 | time 39.88s
epoch  7 | loss=1.8640, acc=0.5700 | time 39.58s
epoch  8 | loss=1.8088, acc=0.6200 | time 39.50s
epoch  9 | loss=1.7663, acc=0.6000 | time 39.12s
epoch 10 | loss=1.7293, acc=0.5700 | time 40.27s
```
![全量微调与特征提取模式对比](../assets/compare_full_vs_feature.png)

## 三、实验结果分析
### 1. 通过 summary 查看模型结构

通过 `summary` 打印 Inception-v3 的网络结构，可以看到模型前部由大量 `Conv2d`、`BatchNorm2d`、激活函数和池化层组成，主要用于提取边缘、纹理等基础视觉特征。

网络中间穿插多个 Inception 模块。这些模块采用不同尺寸的卷积核进行并行处理，再将各分支的结果拼接起来，使模型能够同时利用不同尺度的特征，在增强特征表达能力的同时控制计算量和参数量。

由于 Fashion-MNIST 包含 10 个类别，实验中将预训练模型原来的 1000 类输出层替换为 `nn.Linear(model.fc.in_features, 10)`，使模型最终输出 10 个类别的得分，以适应当前十分类任务。

### 2. 全量微调的训练结果

全量微调的 10 轮测试结果如下：

- Test Loss 从第 1 轮的 **0.9938** 下降到第 4 轮的 **0.5142**；
- 第 5 轮和第 7 轮损失有所反弹，分别为 **0.7676** 和 **0.8008**；
- 第 10 轮 Test Loss 为 **0.6445**；
- Test Accuracy 从第 1 轮的 **0.6800** 提升至第 10 轮的 **0.7800**。

从曲线可以看出，模型前期进步比较明显，第 4 轮已经达到 0.78 的准确率。中间虽然出现回落，但最后两轮又稳定回到 0.78，整体呈现 “前期改善、中间波动、后期回升” 的趋势。这说明全量微调能够让预训练特征逐渐适配 Fashion-MNIST，但由于实验只使用 600 条训练样本，训练轮数也只有 10 轮，结果尚未达到完全平稳的状态。

每轮训练和测试大约需要 95～100 秒，说明 Inception-v3 在 CPU 上进行全量微调的计算开销较大。

### 3. 全量微调和特征提取模式对比

在数据、学习率和训练轮数相同的情况下，两种模式表现出明显差异。

全量微调从第 1 轮开始就取得了 **0.6800** 的测试准确率，最终达到 **0.7800**，Test Loss 也从 0.9938 总体下降至 0.6445。这是因为该模式没有冻结主干网络，预训练参数可以在训练中继续调整，从而更好地适应当前数据集。

特征提取模式只更新新替换的分类头，第 1 轮准确率仅为 **0.1600**，Test Loss 为 **2.2755**。随着训练进行，其 Test Loss 逐步下降至 **1.7293**，准确率最高达到 **0.6200**，最后一轮为 **0.5700**。虽然模型整体有所进步，但收敛速度和最终效果都弱于全量微调。

这一结果说明，冻结主干后保留下来的 ImageNet 特征与 Fashion-MNIST 之间仍存在一定差异，仅训练分类头不足以弥补这种差异。全量微调效果更好，但计算成本也更高；特征提取模式更轻量，却需要更多训练轮数或进一步调整分类头，才能取得更理想的效果。

## 四、实验小结

通过本次实验，我对 Inception-v3 的结构和迁移学习的具体使用方法有了更直观的认识。`summary` 输出让我看到，Inception-v3 并不是简单堆叠卷积层，而是由基础卷积单元和多分支 Inception 模块共同组成。基础卷积层负责提取低层视觉特征，Inception 模块则通过不同感受野的并行分支获得多尺度信息。

在全量微调过程中，模型测试准确率从 0.68 提升到 0.78，说明加载预训练权重并替换最终分类层后，模型能够较好地完成 Fashion-MNIST 十分类任务。训练曲线中的反弹也让我认识到，小样本和较少训练轮数下的结果不一定逐轮变好，只要整体趋势改善，并且后期能够回升，就说明训练仍然有效。

两种迁移方式的对比给我的印象最深。全量微调允许整个网络参与更新，因此能更快适应新任务；特征提取模式只训练分类头，虽然更节省计算，但在本次设置下收敛较慢，最终准确率也更低。这让我真正理解了两种方式各自的适用场景：如果数据较少、希望控制训练成本，可以优先考虑特征提取；如果数据和算力允许，全量微调通常具有更强的适配能力。

本次实验把课上学到的 Inception 和迁移学习知识落实到了数据处理、模型修改、训练测试和结果分析中，也让我进一步熟悉了 PyTorch 的完整训练流程，为之后的图像分类实验打下了基础。
