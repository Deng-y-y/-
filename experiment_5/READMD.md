# 实验五：CNN - 卷积神经网络

> 
>人工智能241 202410315030 邓青阳
>

## 一、实验目的

本实验基于 PyTorch 搭建 LeNet 卷积神经网络，通过训练MNIST手写数字分类模型完成分类任务，旨在通过构建卷积神经网络，同时拓展特征可视化（利用损失曲线、准确率曲线、混淆矩阵定量评估模型分类效果）、错误样本展示、和添加噪音后模型的正确率分析等实验操作来掌握卷积层、池化层和全连接层在图像分类中的作用，理解卷积与池化对图像特征的提取过程和卷积网络的工作机制。

## 二、实验内容

本实验代码分为多个连续单元格，依次完成环境准备、模型训练、结果评估与拓展实验。

### 1.导入必要库

加载本实验需要用到的基础工具包，包括 torch、torchvision 用于构建和加载深度学习模型与数据集，matplotlib、numpy 用来绘图和数值计算，os 用来创建保存结果图片的目录，保证后续所有代码都可以正常调用依赖。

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

### 2.设置超参数和设备

统一指定批次大小、学习率、训练轮数等训练参数，同时自动判断是否存在 GPU 环境，优先使用 GPU 加速训练，没有 GPU 时自动回退到 CPU。把参数集中放在这一块，后续修改实验条件时更加方便，不用分散在代码各处改动。

```
batch_size = 64
lr = 1e-3
epochs = 5
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备：", device)
```

### 3.加载数据

加载 MNIST 数据集并构建数据加载器。利用 torchvision 内置接口读取手写数字数据集，添加归一化等预处理操作，分别划分训练集和测试集；训练集开启随机打乱，提升模型泛化能力，测试集保持顺序用于后续固定样本可视化，DataLoader 则实现批量读取样本，适配网络输入要求。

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

### 4.创建模型

搭建 LeNet 卷积神经网络，输入为 MNIST 的 28×28 单通道图像，网络由两层卷积池化组合、三层全连接层构成。

- 输入：28×28（MNIST 图像尺寸）
- 第一层卷积：卷积核 5×5，padding=2；
- 输出尺寸：28+2x2-5+1=28x28，通道数为6
- 第一层池化：池化核 2×2，stride=2；输出尺寸：28/2=14x14，通道数为6
- 第二层卷积：卷积核 5×5，无填充；输出尺寸：14-5+1=10x10，通道数为16
- 第二层池化：池化核 2×2，stride=2；输出尺寸：10/2=5x5，通道数为16
- 第一层全连接：输入为16x5x5，输出 120，将卷积特征映射到更高层次的语义空间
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

### 5：训练与测试

> 训练阶段开启模型训练模式，使用交叉熵损失作为分类损失，Adam 优化器更新网络权重。每一轮训练中，分批读取训练图像与标签，送入网络前向传播得到预测结果，计算损失；随后反向传播求出梯度，调用优化器更新参数，累加全部训练样本的损失，最后求平均训练损失。
> 测试阶段切换为评估模式，关闭梯度计算，避免参数更新；在测试集上只做前向推理，计算测试损失和预测正确样本数量，得到测试准确率。每一轮训练结束后，把训练损失、测试损失、测试准确率存入列表，供后续绘图使用。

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

### 6：绘制损失值曲线和准确率曲线

拿到每一轮训练记录之后，绘制损失曲线和准确率曲线。两张图分别展示训练、测试损失变化趋势和测试准确率随轮次的变化，用来判断模型是否收敛、有没有出现过拟合或者欠拟合，图像直接保存到 res 文件夹，作为实验结果分析依据。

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
![loss_acc_curve](../assets/loss_acc_curve.png)


### 7：绘制混淆矩阵

混淆矩阵可以直观看到每一类数字被预测成其他类别的分布情况，能够定位模型最容易混淆的类别，不再只依靠单一的准确率数值判断模型效果，同样输出图片存入结果目录。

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

![confusion_matrix](../assets/confusion_matrix.png)

混淆矩阵图中几乎97%的数据都处于其对角线的位置上，表示在测试数据集上表现良好。通过混淆矩阵也不难看出，主要的错误出在4/9或5/3或7/9这些上。我通过再次遍历测试集，筛选出预测标签和真实标签不一致的样本，把这些错分图像绘制出来，观察出错样本本身的特点。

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
发现大部分是因为有相似度所以出错，这样的错误大部分无法避免。
![mistakes](../assets/mistakes.png)

### 8：可视化每层效果、多通道特征图

可视化网络各层输出效果，也就是卷积提取到的特征图。先提取单张样本经过网络中间卷积层之后的特征，展示单样本在不同通道上的响应；再汇总多通道特征，对比原始图像和卷积之后提取出来的边缘、纹理信息，直观解释卷积核到底学习到了什么样的图像特征，帮助理解特征提取过程。

```
# 单样本各通道特征图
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

![Conv1 Feature Maps](../assets/Conv1%20Feature%20Maps.png)
![Pool1 Feature Maps](../assets/Pool1%20Feature%20Maps.png)
![Conv2 Feature Maps](../assets/Conv2%20Feature%20Maps.png)
![Pool2 Feature Maps](../assets/Pool2%20Feature%20Maps.png)

```
# 多通道汇总特征图
feat_sum = feat1.squeeze().cpu().sum(dim=0)
plt.figure(figsize=(4,4))
plt.imshow(feat_sum, cmap="gray")
plt.title("Conv1 Sum over Channels")
plt.axis("off")
plt.savefig("res/feat_sum.png", dpi=300)
plt.show()
```

![multi_sample_feature](../assets/multi_sample_feature%20(1).png)

### 9：添加噪声干扰 + 准确率测试

完成基础 CNN 的效果验证与特征可视化之后，为了分析噪声对卷积神经网络分类性能的影响，我对测试图像添加了高斯噪声、椒盐噪声两种干扰，其中高斯噪声服从正态分布，给图像像素叠加连续随机扰动；椒盐噪声是随机将一部分像素置为纯白或者纯黑，模拟图像上的黑白噪点。代码中封装了统一的测试函数，通过传入不同噪声函数在固定好的模型上推理，最终输出对应准确率。并同时选取 5 张测试样本，绘制干净图像、加高斯噪声图像、加椒盐噪声图像的对比图，直观展示两种噪声对图像的改变效果。

```
# 定义两种噪声函数
def add_gaussian_noise(img_tensor, sigma):
    noise = torch.randn_like(img_tensor) * sigma
    noisy = img_tensor + noise
    return torch.clamp(noisy, 0.0, 1.0)

def add_salt_pepper_noise(x, prob):
    noisy = x.clone()
    r = torch.rand_like(x)
    noisy[r < prob/2] = 1.0
    noisy[r > 1 - prob/2] = 0.0
    return noisy

sigma_list = [0, 0.05, 0.1, 0.2, 0.3, 0.4]
sp_prob_list = [0, 0.05, 0.1, 0.2, 0.3, 0.4]
gauss_accs = []
sp_accs = []
model.eval()

# 高斯噪声测试
for sigma in sigma_list:
    correct, total = 0, 0
    with torch.no_grad():
        for img, label in test_loader:
            img = img.to(device)
            img_noisy = add_gaussian_noise(img, sigma)
            out = model(img_noisy)
            pred = torch.argmax(out, dim=1)
            correct += (pred == label.to(device)).sum().item()
            total += img.size(0)
    gauss_accs.append(correct / total)
    print(f"gaussian sigma {sigma:.2f}, acc {gauss_accs[-1]:.4f}")

# 椒盐噪声测试
for p in sp_prob_list:
    correct, total = 0, 0
    with torch.no_grad():
        for img, label in test_loader:
            img = img.to(device)
            img_noisy = add_salt_pepper_noise(img, p)
            out = model(img_noisy)
            pred = torch.argmax(out, dim=1)
            correct += (pred == label.to(device)).sum().item()
            total += img.size(0)
    sp_accs.append(correct / total)
    print(f"salt-pepper prob {p:.2f}, acc {sp_accs[-1]:.4f}")
```
![noise_compare](../assets/noise_compare.png)

### 10：噪声 - 准确率曲线

根据上一步得到的数据绘制对比曲线，横轴为噪声强度，纵轴为对应准确率，蓝色为高斯噪声，橙色为椒盐噪声，可直观对比出两种噪声对模型性能的影响差异，观察随着噪声变强准确率下降的快慢。
```
plt.figure(figsize=(6,4))
plt.plot(sigma_list, gauss_accs, marker="o", label="Gaussian noise")
plt.plot(sp_prob_list, sp_accs, marker="s", label="Salt & Pepper noise")
plt.xlabel("noise intensity")
plt.ylabel("test accuracy")
plt.title("Noise Robustness Comparison")
plt.legend()
plt.grid(True)
plt.savefig("res/noise_acc_curve.png", dpi=300)
plt.show()
```
![noise_compare_curve](../assets/noise_compare_curve.png)

## 三、实验结果分析

1. **通过训练日志和可视化训练曲线分析**
查看训练日志可以发现，模型最终在测试集上的准确率稳定高于98%，证明网络已经较好地学习到MNIST手写数字的特征，分类效果理想。对照损失曲线和准确率曲线能够看出，训练与测试损失同步降低并慢慢趋于稳定，训练和测试准确率也同步收敛，两者之间差距很小，模型既没有欠拟合，也没有发生明显过拟合，整体训练状态良好。

2. **通过混淆矩阵分析**
实验中绘制了模型预测结果的混淆矩阵。矩阵上大部分样本都分布在对角线上，代表预测结果和真实标签相符，模型整体分类精度较高。少数预测出错的情况大多发生在外形比较接近的数字之间，像4和9、3和5、7和9这几类数字。结合被错误分类的样本图片也能够看出，被模型认错的图像大多字迹模糊、笔画缺失或者变形严重。这类样本本身辨识度就不高，人去分辨也容易出错，这些错误大部分无法避免，但的确是模型出现误预测的主要原因。

3. **通过网络层结果图分析**
卷积层、池化层的特征图可视化，直观呈现了卷积神经网络提取特征的过程。浅层卷积优先捕捉边缘、笔画这类基础低级特征；经过第一次池化之后，特征图尺寸减半，在保留数字主体结构的同时滤除一部分无关干扰。第二层卷积会提取更抽象的组合特征，比如数字的弯折、交叉结构；第二次池化继续压缩特征的空间大小。网络越深，特征图对人来说越难看懂，但这些抽象信息正是模型区分不同数字的核心依据。可视化结果验证了卷积搭配池化，能够一层一层筛选出关键特征，符合CNN的设计思路。

4. **噪声鲁棒性分析**
本次实验还分别测试了高斯噪声与椒盐噪声两种干扰下模型的表现。在噪声强度较低时，两种噪声带来的准确率下降都比较平缓，说明CNN对少量扰动具备一定的适应能力。随着噪声强度持续增加，二者的准确率都出现明显下滑：椒盐噪声会随机抹除像素点，直接破坏数字轮廓；高斯噪声给整张图叠加均匀随机扰动，弱化边缘信息。对比来看，同等强度下模型对椒盐噪声会更加敏感，轮廓信息一旦被破坏，分类效果衰减更快。整体而言，卷积网络只能容忍小幅噪声，高强度干扰会毁掉图像有效特征，识别能力显著降低。


## 四、实验小结

通过本次CNN卷积神经网络实验，我对卷积、池化以及分层提取特征的机制有了更具象的理解。在搭建LeNet、编写训练流程的同时，借助特征图可视化，看到网络从手写数字图像中逐层提取信息：浅层抓取边缘笔画，深层形成抽象结构特征，把之前学到的图像基础、特征提取相关知识串联起来。

在代码实现上，我巩固了PyTorch完整训练评估流程，结合损失曲线、混淆矩阵来分析模型表现。而高斯噪声、椒盐噪声这组对照实验，让我把图像处理里的噪声概念和深度学习模型性能联系在了一起。之前只学过图像加噪，这次才直观看到噪声会破坏模型依赖的特征，直接影响分类效果，理解了模型鲁棒性的实际意义。

这次实验串联起前面图像处理、机器学习模型评估的内容，既加深了我对CNN理论的了解，也锻炼了代码调试与可视化分析能力。我意识到评估模型不能只看干净数据上的准确率，还要考虑真实环境里的各类干扰。这为后续学习更复杂的图像模型打下基础，也让我学会把不同阶段学到的知识结合起来综合分析实验结果。

