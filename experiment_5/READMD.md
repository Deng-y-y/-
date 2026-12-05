# 实验五：CNN - 卷积神经网络

> 
> 202310310169 顾禹东
> 仓库地址：[https://github.com/Guyudong1/CV_exp/tree/main/5th.exp](https://github.com/Guyudong1/CV_exp/tree/main/5th.exp)
> 文件说明：本实验核心代码存放在 `code.ipynb`，所有绘图输出、分析结果图片保存在 `res` 文件夹下。
> 本实验基于 PyTorch 搭建卷积神经网络，在 MNIST 手写数字数据集上完成分类任务，同时拓展特征可视化、错误样本分析、噪声鲁棒性测试等附加实验，直观理解卷积网络的工作机制。

## 一、实验目的

1. 掌握卷积神经网络的基本结构，理解卷积层、池化层、激活层的作用，对比卷积网络与全连接网络的差异。
2. 熟悉使用 PyTorch 搭建 LeNet 网络，完成 MNIST 手写数字数据集的训练、验证流程。
3. 学会利用损失曲线、准确率曲线、混淆矩阵定量评估模型分类效果。
4. 通过错误样本可视化、卷积特征图可视化，直观观察模型的提取特征与识别缺陷。
5. 完成椒盐噪声鲁棒性拓展实验，分析噪声对卷积神经网络分类性能的影响。

## 二、实验内容

本实验代码分为多个连续单元格，依次完成环境准备、模型训练、结果评估与拓展实验。

### Cell 1：导入库

第一个单元格为库导入部分，加载本实验需要用到的基础工具包，包括 torch、torchvision 用于构建和加载深度学习模型与数据集，matplotlib、numpy 用来绘图和数值计算，os 用来创建保存结果图片的目录，保证后续所有代码都可以正常调用依赖。

```
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# 创建结果保存文件夹
os.makedirs("res", exist_ok=True)
```

### Cell 2：设置超参数和设备

紧接着第二个单元格设置训练超参数与运行设备。这里统一指定批次大小、学习率、训练轮数等训练参数，同时自动判断是否存在 GPU 环境，优先使用 GPU 加速训练，没有 GPU 时自动回退到 CPU。把参数集中放在这一块，后续修改实验条件时更加方便，不用分散在代码各处改动。

```
batch_size = 64
lr = 1e-3
epochs = 5
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备：", device)
```

### Cell 3：加载数据

第三个单元格负责加载 MNIST 数据集并构建数据加载器。利用 torchvision 内置接口读取手写数字数据集，添加归一化等预处理操作，分别划分训练集和测试集；训练集开启随机打乱，提升模型泛化能力，测试集保持顺序用于后续固定样本可视化，DataLoader 则实现批量读取样本，适配网络输入要求。

```
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
```

### Cell 4：创建模型

第四个单元格搭建 LeNet 卷积神经网络，输入为 MNIST 的 28×28 单通道图像，网络由两层卷积池化组合、三层全连接层构成。

- 输入：28×28（MNIST 图像尺寸）
- 第一层卷积：卷积核 5×5，padding=2；输出尺寸：\(28+2\times2-5+1=28\times28\)，通道数 6
- 第一层池化：池化核 2×2，stride=2；输出尺寸：\(28/2=14\times14\)，通道数 6
- 第二层卷积：卷积核 5×5，无填充；输出尺寸：\(14-5+1=10\times10\)，通道数 16
- 第二层池化：池化核 2×2，stride=2；输出尺寸：\(10/2=5\times5\)，通道数 16
- 第一层全连接：输入为 \(16\times5\times5\)，输出 120，将卷积特征映射到更高层次的语义空间
- 第二层全连接：输入 120，输出 84，进一步抽象特征
- 第三层全连接：输入 84，输出 10，作为分类层，对应 MNIST 的 10 个数字类别

卷积后使用 ReLU 激活函数，池化采用最大池化。定义网络后实例化模型并迁移到前面选定的设备上。

```
class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

model = LeNet().to(device)
```

### Cell 5：训练与测试

本单元格拆分为训练阶段和测试阶段两部分。训练阶段开启模型训练模式，使用交叉熵损失作为分类损失，Adam 优化器更新网络权重。每一轮训练中，分批读取训练图像与标签，送入网络前向传播得到预测结果，计算损失；随后反向传播求出梯度，调用优化器更新参数，累加全部训练样本的损失，最后求平均训练损失。测试阶段切换为评估模式，关闭梯度计算，避免参数更新；在测试集上只做前向推理，计算测试损失和预测正确样本数量，得到测试准确率。每一轮训练结束后，把训练损失、测试损失、测试准确率存入列表，供后续绘图使用。

```
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=lr)

train_loss_list = []
test_loss_list = []
acc_list = []

for epoch in range(epochs):
    # 训练阶段
    model.train()
    train_loss = 0.0
    for img, label in train_loader:
        img, label = img.to(device), label.to(device)
        optimizer.zero_grad()
        out = model(img)
        loss = criterion(out, label)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * img.size(0)
    train_loss /= len(train_loader.dataset)

    # 测试阶段
    model.eval()
    test_loss = 0.0
    correct = 0
    with torch.no_grad():
        for img, label in test_loader:
            img, label = img.to(device), label.to(device)
            out = model(img)
            loss = criterion(out, label)
            test_loss += loss.item() * img.size(0)
            pred = torch.argmax(out, dim=1)
            correct += (pred == label).sum().item()
    test_loss /= len(test_loader.dataset)
    acc = correct / len(test_loader.dataset)

    train_loss_list.append(train_loss)
    test_loss_list.append(test_loss)
    acc_list.append(acc)
    print(f"Epoch {epoch+1:2d} | train_loss:{train_loss:.4f} | test_loss:{test_loss:.4f} | acc:{acc:.4f}")
```

### Cell 6：损失值曲线和准确率曲线

拿到每一轮训练记录之后，第六个单元格绘制损失曲线和准确率曲线。两张图分别展示训练、测试损失变化趋势和测试准确率随轮次的变化，用来判断模型是否收敛、有没有出现过拟合或者欠拟合，图像直接保存到 res 文件夹，作为实验结果分析依据。

```
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(train_loss_list, label="train loss")
plt.plot(test_loss_list, label="test loss")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.legend()
plt.title("Loss Curve")

plt.subplot(1,2,2)
plt.plot(acc_list, label="test accuracy", color="orange")
plt.xlabel("epoch")
plt.ylabel("accuracy")
plt.legend()
plt.title("Accuracy Curve")
plt.tight_layout()
plt.savefig("res/loss_acc.png", dpi=300)
plt.show()
```

### Cell 7：混淆矩阵

第七个单元格绘制混淆矩阵。混淆矩阵可以直观看到每一类数字被预测成其他类别的分布情况，能够定位模型最容易混淆的类别，不再只依靠单一的准确率数值判断模型效果，同样输出图片存入结果目录。

```
model.eval()
all_pred = []
all_label = []
with torch.no_grad():
    for img, label in test_loader:
        img = img.to(device)
        out = model(img)
        pred = torch.argmax(out, dim=1).cpu().numpy()
        all_pred.extend(pred)
        all_label.extend(label.numpy())

cm = np.zeros((10,10), dtype=int)
for t, p in zip(all_label, all_pred):
    cm[t, p] += 1

plt.figure(figsize=(8,6))
plt.imshow(cm, cmap="Blues")
for i in range(10):
    for j in range(10):
        plt.text(j, i, str(cm[i,j]), ha="center", va="center")
plt.xticks(range(10))
plt.yticks(range(10))
plt.xlabel("predict")
plt.ylabel("true")
plt.title("Confusion Matrix")
plt.colorbar()
plt.savefig("res/confusion_matrix.png", dpi=300)
plt.show()
```

### Cell 8：错误样本可视化

在整体模型效果评估完成之后，第八个单元格进行错误样本可视化。遍历测试集，筛选出预测标签和真实标签不一致的样本，把这些错分图像绘制出来，观察出错样本本身的特点，分析模型识别失败的直观原因，为后续的实验讨论提供样本支撑。

```
model.eval()
err_imgs = []
err_true = []
err_pred = []
with torch.no_grad():
    for img, label in test_loader:
        img = img.to(device)
        out = model(img)
        pred = torch.argmax(out, dim=1).cpu()
        for i in range(img.size(0)):
            if pred[i] != label[i]:
                err_imgs.append(img[i].cpu().squeeze())
                err_true.append(label[i].item())
                err_pred.append(pred[i].item())
            if len(err_imgs) >= 8:
                break
        if len(err_imgs) >= 8:
            break

plt.figure(figsize=(10,5))
for idx in range(len(err_imgs)):
    plt.subplot(2,4,idx+1)
    plt.imshow(err_imgs[idx], cmap="gray")
    plt.title(f"T:{err_true[idx]} P:{err_pred[idx]}")
    plt.axis("off")
plt.tight_layout()
plt.savefig("res/error_samples.png", dpi=300)
plt.show()
```

### Cell 9 & 10：可视化每层效果、多通道特征图

第九、第十个单元格用来可视化网络各层输出效果，也就是卷积提取到的特征图。第九个单元格提取单张样本经过网络中间卷积层之后的特征，展示单样本在不同通道上的响应；第十个单元格汇总多通道特征，对比原始图像和卷积之后提取出来的边缘、纹理信息，直观解释卷积核到底学习到了什么样的图像特征，帮助理解特征提取过程。

```
# Cell9：单样本各通道特征图
model.eval()
img, label = next(iter(test_loader))
img = img[:1].to(device)

feat1 = model.relu(model.conv1(img))
feat2 = model.relu(model.conv2(model.pool(feat1)))

feat = feat1.squeeze().cpu()
plt.figure(figsize=(12,2))
for c in range(feat.size(0)):
    plt.subplot(1,6,c+1)
    plt.imshow(feat[c], cmap="gray")
    plt.title(f"ch{c}")
    plt.axis("off")
plt.suptitle("Conv1 Feature Maps")
plt.tight_layout()
plt.savefig("res/feat_conv1.png", dpi=300)
plt.show()
```

```
# Cell10：多通道汇总特征图
feat_sum = feat1.squeeze().cpu().sum(dim=0)
plt.figure(figsize=(4,4))
plt.imshow(feat_sum, cmap="gray")
plt.title("Conv1 Sum over Channels")
plt.axis("off")
plt.savefig("res/feat_sum.png", dpi=300)
plt.show()
```

### Cell 11：添加椒盐噪声 + 准确率测试

完成基础 CNN 的效果验证与特征可视化之后，第十一个单元格开展噪声鲁棒性拓展实验。这里对测试图像添加不同强度的椒盐噪声，构建带噪声的测试样本，输入已经训练好的固定模型，在不同噪声等级下分别测试模型分类准确率，记录噪声强度和准确率之间的对应关系，用来检验卷积网络对图像扰动的抵抗能力。

```
def add_salt_pepper_noise(x, prob):
    noisy = x.clone()
    r = torch.rand_like(x)
    noisy[r < prob/2] = 1.0
    noisy[r > 1 - prob/2] = 0.0
    return noisy

noise_levels = [0, 0.05, 0.1, 0.2, 0.3, 0.4]
noise_accs = []
model.eval()

for p in noise_levels:
    correct = 0
    total = 0
    with torch.no_grad():
        for img, label in test_loader:
            img = img.to(device)
            img_noisy = add_salt_pepper_noise(img, p)
            out = model(img_noisy)
            pred = torch.argmax(out, dim=1)
            correct += (pred == label.to(device)).sum().item()
            total += img.size(0)
    noise_accs.append(correct / total)
    print(f"noise {p:.2f}, acc {noise_accs[-1]:.4f}")
```

### Cell 12：噪声 - 准确率曲线

最后第十二个单元格根据噪声实验得到的数据绘制对比曲线，横轴为噪声强度，纵轴为对应准确率，清晰呈现噪声不断增加时模型性能的衰减规律。结合这张图，我们可以分析 CNN 的抗干扰特性，对比干净图像和噪声图像下模型表现的差异，完成整个拓展实验的结果可视化与定量分析。

```
plt.figure(figsize=(6,4))
plt.plot(noise_levels, noise_accs, marker="o")
plt.xlabel("salt-pepper noise probability")
plt.ylabel("test accuracy")
plt.title("Noise Robustness")
plt.grid(True)
plt.savefig("res/noise_acc_curve.png", dpi=300)
plt.show()
```

## 三、实验结果分析

1. **训练曲线分析**：训练损失与测试损失随着训练轮次增加逐步下降并趋于平稳，测试准确率持续上升后收敛，说明模型顺利拟合 MNIST 数据集，没有明显的过拟合现象。
2. **混淆矩阵分析**：大部分数字分类正确，少数类别之间容易混淆，例如手写风格相近的数字，这也是模型错误预测的主要来源。
3. **错误样本分析**：错分样本大多本身书写模糊、笔画残缺，人眼也较难分辨，说明模型对质量较差的输入识别能力有限。
4. **卷积特征可视化分析**：卷积层不同通道提取到不同的边缘、轮廓信息，多通道叠加之后组合出完整的数字特征，验证了卷积网络局部特征提取的核心思想。
5. **噪声鲁棒性分析**：在低强度椒盐噪声下模型准确率下降幅度较小；随着噪声概率持续升高，图像信息被大量破坏，模型准确率快速下滑，说明 CNN 具备一定的抗噪能力，但对高强度噪声比较敏感。

## 四、实验小结

本次实验成功搭建 LeNet 卷积神经网络，完成 MNIST 手写数字分类任务。通过训练曲线、混淆矩阵定量评估模型效果，配合错误样本、卷积特征图可视化，直观理解卷积、池化操作提取图像特征的原理。额外的椒盐噪声鲁棒性实验，让我认识到 CNN 的性能会受图像质量影响。

本次实验也存在可以改进的地方：可以调整网络深度、加入正则化方法进一步提升泛化能力；也可以更换其他噪声类型，更加全面地测试模型鲁棒性。整体而言，本次实验加深了我对卷积神经网络工作流程的理解。
