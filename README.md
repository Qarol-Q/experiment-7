# 实验七：ResNet残差网络与迁移学习

**实验环境：** JupyterLab (Anaconda) / Python 3.x / PyTorch / torchvision / CUDA / NumPy / Matplotlib / scikit-learn / seaborn / torchsummary

---

## 一、实验目的

1. 掌握 PyTorch 深度学习框架的基本使用方法，包括张量操作、数据集加载、模型构建、训练与测试流程。
2. 理解 ResNet-18 残差网络的基本结构，掌握 `BasicBlock` 残差模块、通道倍增与特征图下采样的设计思想。
3. 理解迁移学习的基本原理，学会加载官方预训练权重并对分类层进行微调，完成小样本图像分类任务。
4. 掌握将单通道、低分辨率图像（FashionMNIST，1×28×28）预处理为 ResNet 标准输入格式（3×224×224）的方法。
5. 学会使用 `torchsummary` 分析模型结构与参数量，使用损失/准确率曲线、混淆矩阵评估模型性能，并通过控制变量实验对比预训练权重对收敛速度和分类精度的影响。

---

## 二、实验内容与步骤

### 2.1 导入依赖包与环境配置

  导入 PyTorch 核心库、神经网络模块、优化器、函数式接口、数据集子集工具以及 torchvision 中的数据集、预处理和模型模块。同时导入 Matplotlib、torchsummary、scikit-learn 混淆矩阵、seaborn 和 NumPy，用于可视化与结果评估。

```python
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Subset, DataLoader
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
from torchsummary import summary
from sklearn.metrics import confusion_matrix
import seaborn as sns

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
```

设置超参数：

```python
batch_size = 16
epochs = 10
```

---

### 2.2 数据集加载与预处理

  实验实际采用 `FashionMNIST` 数据集（10 类服饰图像）。由于 ResNet-18 预训练权重默认输入为 `3×224×224`，而 FashionMNIST 原始图像为 `1×28×28`，因此通过 `transforms.Compose` 进行尺寸放大与灰度图转三通道：

```python
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
])
```

为降低训练成本，使用 `np.random.default_rng(42)` 随机抽取 `1/n` 的子集：

- 主实验取 `n=5`：训练集 12000 张，测试集 2000 张；
- 迁移学习对比实验取 `n=10`：训练集 6000 张，测试集 1000 张。

```python
rng = np.random.default_rng(SEED)
train_idx = rng.choice(len(train_full), len(train_full) // n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full) // n, replace=False)

train_dataset = Subset(train_full, train_idx)
test_dataset = Subset(test_full, test_idx)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
```

---

### 2.3 构建 ResNet-18 模型与迁移学习设置

加载 torchvision 官方 ResNet-18 预训练权重，并将最后的全连接层 `model.fc` 替换为输出 10 类的线性层；预训练模型使用较小学习率 `1e-4` 进行微调：

```python
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 10)
model = model.to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-4)
```

打印模型结构摘要：

```python
summary(model, input_size=(3, 224, 224), device=str(device))
```

无预训练对比实验中，使用 `models.resnet18(weights=None)` 从零初始化，并将学习率调大为 `1e-3` 以加快收敛。

---

### 2.4 模型训练与测试循环

每个 Epoch 先在训练集上执行前向传播、交叉熵损失计算、反向传播与 Adam 参数更新；再切换到 `model.eval()` 并在 `torch.no_grad()` 下测试，累计测试损失与正确预测数，同时保存预测标签与真实标签用于混淆矩阵。

```python
for epoch in range(epochs):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()

    model.eval()
    correct, total_loss = 0, 0.0
    preds_epoch, labels_epoch = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += F.cross_entropy(out, y, reduction="sum").item()
            preds = out.argmax(1)
            correct += (preds == y).sum().item()
            preds_epoch.extend(preds.cpu().numpy())
            labels_epoch.extend(y.cpu().numpy())

    acc = correct / len(test_dataset)
    avg_loss = total_loss / len(test_dataset)
    print(f"Epoch [{epoch+1}/{epochs}] TrainLoss: ... TestLoss: {avg_loss:.4f} Acc: {acc:.4f}")
```

---

### 2.5 结果可视化与迁移学习对比实验

将每个 Epoch 的测试损失与准确率保存为列表，绘制双联曲线并保存；训练结束后使用最终一轮预测结果绘制混淆矩阵：

```python
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(losses, marker='o')
plt.title("Test Loss Curve")
plt.subplot(1, 2, 2)
plt.plot(accs, marker='o')
plt.title("Test Accuracy Curve")
plt.tight_layout()
plt.savefig("res/resnet18_loss_acc.png")
```

```python
cm = confusion_matrix(all_labels, all_preds)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.savefig("res/resnet18_confusion_matrix.png")
```

  迁移学习对比实验分别训练“无预训练权重（lr=1e-3）”和“有预训练权重（lr=1e-4）”两个 ResNet-18 模型，并将二者的测试 Loss 与 Accuracy 曲线绘制在同一张图中：

```python
plt.plot(losses_pretrain, 'o-', label='With Pretrained Weights', color='red')
plt.plot(losses_no_pretrain, 's-', label='Without Pretrained Weights', color='green')
plt.savefig("res/resnet18_loss_acc_comparison.png")
```

---

## 三、实验结果与分析

### 1. 模型结构打印结果分析

**【图片放置位置 1：在此处插入模型结构摘要截图，包含 Conv2d-1 ~ Linear-68 以及 Total params: 11,181,642 部分】**

从 `summary` 输出可以看到：

- 输入尺寸为 `3×224×224`；
- 第一层特征提取由 `Conv2d + BatchNorm2d + ReLU + MaxPool2d` 组成：
  - `Conv2d-1`：64 个卷积核，输出 `64×112×112`，参数量 9,408；
  - `BatchNorm2d-2`：对 64 通道归一化；
  - `ReLU-3`：非线性激活；
  - `MaxPool2d-4`：最大池化，输出降为 `64×56×56`；
- 网络主体包含 8 个 `BasicBlock` 残差模块。每个残差块内部包含两层 `Conv2d + BatchNorm2d + ReLU`，并通过恒等映射或 `1×1` 卷积实现快捷连接（跳跃连接封装在 `BasicBlock` 内，`summary` 中不单独显示）；
- 每经过两个残差块，通道数翻倍、特征图尺寸减半：
  - `64×56×56 → 128×28×28 → 256×14×14 → 512×7×7`；
- 最后经 `AdaptiveAvgPool2d` 得到 `512×1×1`，再由 `Linear-68` 输出 10 类，该层参数量为 `512×10+10=5,130`；
- 模型总参数量为 **11,181,642**，全部可训练；输入占用约 0.57 MB，前向/反向传播约 62.79 MB，参数量约 42.65 MB，预估总显存约 106.01 MB。

ResNet 的残差连接能够缓解深层网络中的梯度消失和性能退化问题，因此网络在通道数翻倍、空间分辨率降低的过程中仍能稳定训练，并逐步提取从边缘纹理到高层语义的特征。

---

### 2. 预训练模型训练日志与曲线分析

主实验（`n=5`，训练样本 12000，测试样本 2000，预训练权重，`lr=1e-4`，Adam）运行日志如下：

```text
Epoch [1/10]  TrainLoss: 0.4066  TestLoss: 0.3225  Acc: 0.8830
Epoch [2/10]  TrainLoss: 0.2229  TestLoss: 0.2611  Acc: 0.9080
Epoch [3/10]  TrainLoss: 0.1633  TestLoss: 0.2432  Acc: 0.9190
Epoch [4/10]  TrainLoss: 0.1137  TestLoss: 0.2575  Acc: 0.9185
Epoch [5/10]  TrainLoss: 0.0844  TestLoss: 0.2853  Acc: 0.9170
Epoch [6/10]  TrainLoss: 0.0585  TestLoss: 0.2395  Acc: 0.9300
Epoch [7/10]  TrainLoss: 0.0459  TestLoss: 0.3701  Acc: 0.9055
Epoch [8/10]  TrainLoss: 0.0385  TestLoss: 0.3018  Acc: 0.9310
Epoch [9/10]  TrainLoss: 0.0401  TestLoss: 0.2970  Acc: 0.9195
Epoch [10/10] TrainLoss: 0.0335  TestLoss: 0.2985  Acc: 0.9265
```

**【图片放置位置 2：在此处插入 `res/resnet18_loss_acc.png`，即 Test Loss Curve 与 Test Accuracy Curve 双联图】**

分析：

- **训练损失**从 0.4066 持续下降至 0.0335，说明模型对训练子集拟合良好；
- **测试准确率**从第 1 轮 0.8830 快速升至第 2 轮 0.9080，随后稳定在 0.918～0.931 之间，最高为第 8 轮 0.9310，最终 0.9265；
- **测试损失**整体下降（0.3225 → 0.2985），但中间存在明显波动：第 7 轮 TestLoss 突增至 0.3701、Acc 降至 0.9055，第 8 轮又恢复到 0.9310；
- 原因主要有两点：一是主实验仅随机抽取了 20% 的数据，测试集只有 2000 张，单轮评估的统计波动较大；二是 `Adam + 1e-4` 在后期训练损失已很低（0.03 左右）时，模型出现轻微过拟合和参数震荡，属于小样本迁移学习中的正常现象；
- 总体来看，预训练模型前期收敛快、最终性能较好，泛化能力达标。

---

### 3. 混淆矩阵分析

**【图片放置位置 3：在此处插入 `res/resnet18_confusion_matrix.png`】**

从混淆矩阵（类别：T-shirt/top、Trouser、Pullover、Dress、Coat、Sandal、Shirt、Sneaker、Bag、Ankle boot）可以看到：

- 对角线数值普遍较高：Trouser 200、Pullover 208、Sandal 203、Sneaker 202、Bag 196、Ankle boot 184、Coat 176、Dress 167、T-shirt/top 159、Shirt 158；
- 分类效果最好的类别是 **Trouser、Pullover、Sandal、Sneaker、Bag**，这些类别形状/纹理区分度较高；
- 主要误判集中在 **Shirt**：
  - Shirt 被误分为 T-shirt/top 14 例、Pullover 15 例、Coat 18 例、Dress 6 例；
  - T-shirt/top 也被误分为 Shirt 21 例、Pullover 9 例；
  - Coat 被误分为 Pullover 9 例；
- 鞋类中存在少量 Sneaker 与 Ankle boot 互混（Ankle boot→Sneaker 5 例，Sneaker→Ankle boot 3 例）；
- 这与 FashionMNIST 中上衣类外形高度相似、分辨率放大后仍保留模糊纹理的客观特点一致。整体来看，模型对多数类别分类准确，仅在外观相似类别之间存在有限误判。

---

### 4. 迁移学习对比实验分析

对比实验取 `n=10`（训练 6000，测试 1000），无预训练使用 `lr=1e-3`，有预训练使用 `lr=1e-4`。日志如下：

**无预训练权重：**

```text
Epoch [1/10]  TrainLoss: 0.8348  TestLoss: 0.7391  Acc: 0.6980
Epoch [2/10]  TrainLoss: 0.5613  TestLoss: 0.5244  Acc: 0.8010
Epoch [3/10]  TrainLoss: 0.4606  TestLoss: 0.4275  Acc: 0.8400
Epoch [4/10]  TrainLoss: 0.4086  TestLoss: 0.4574  Acc: 0.8390
Epoch [5/10]  TrainLoss: 0.3795  TestLoss: 0.3822  Acc: 0.8630
Epoch [6/10]  TrainLoss: 0.3332  TestLoss: 0.4031  Acc: 0.8610
Epoch [7/10]  TrainLoss: 0.2980  TestLoss: 0.9959  Acc: 0.7160
Epoch [8/10]  TrainLoss: 0.2728  TestLoss: 0.3575  Acc: 0.8670
Epoch [9/10]  TrainLoss: 0.2393  TestLoss: 0.3424  Acc: 0.8840
Epoch [10/10] TrainLoss: 0.2122  TestLoss: 0.4227  Acc: 0.8680
```

**有预训练权重：**

```text
Epoch [1/10]  TrainLoss: 0.4994  TestLoss: 0.3274  Acc: 0.8730
Epoch [2/10]  TrainLoss: 0.2567  TestLoss: 0.3919  Acc: 0.8620
Epoch [3/10]  TrainLoss: 0.1707  TestLoss: 0.3210  Acc: 0.8910
Epoch [4/10]  TrainLoss: 0.1189  TestLoss: 0.3043  Acc: 0.9020
Epoch [5/10]  TrainLoss: 0.0768  TestLoss: 0.2993  Acc: 0.9050
Epoch [6/10]  TrainLoss: 0.0631  TestLoss: 0.2880  Acc: 0.9050
Epoch [7/10]  TrainLoss: 0.0438  TestLoss: 0.3513  Acc: 0.8970
Epoch [8/10]  TrainLoss: 0.0445  TestLoss: 0.3373  Acc: 0.9030
Epoch [9/10]  TrainLoss: 0.0385  TestLoss: 0.3830  Acc: 0.9060
Epoch [10/10] TrainLoss: 0.0336  TestLoss: 0.3026  Acc: 0.9170
```

**【图片放置位置 4：在此处插入 `res/resnet18_loss_acc_comparison.png`，即 Test Loss Curve Comparison 与 Test Accuracy Curve Comparison 对比图】**

分析：

- **收敛速度与初始性能**：有预训练模型第 1 轮准确率就达到 0.8730，测试损失 0.3274；无预训练模型第 1 轮准确率仅 0.6980，测试损失 0.7391，说明预训练权重已经把 ImageNet 上的通用视觉特征迁移过来，模型无需从零学习底层边缘、纹理特征；
- **最终精度**：10 轮后有预训练模型准确率 0.9170，无预训练模型 0.8680，相差约 4.9 个百分点；有预训练模型训练损失 0.0336，明显低于无预训练模型的 0.2122；
- **稳定性**：无预训练模型第 7 轮出现 TestLoss=0.9959、Acc=0.7160 的剧烈退化，说明较大学习率 `1e-3` 在没有预训练稳定初始化的情况下容易导致参数震荡；有预训练模型整体曲线更平稳；
- 该结果与课堂内容一致：迁移学习利用大规模数据预训练得到的通用特征，可以在小数据、少轮次条件下显著加快收敛并提升最终性能。

---

## 四、实验小结与心得

### 1. 技术收获

1. 深入理解了 ResNet-18 的网络结构与残差学习机制：第一层为 `Conv+BN+ReLU+MaxPool`，之后由 8 个 `BasicBlock` 堆叠；每两个残差块通道翻倍、特征图减半，最后经全局平均池化与全连接层分类；残差跳跃连接封装在 `BasicBlock` 中，有效缓解深层网络梯度消失问题。
2. 掌握了迁移学习的标准流程：加载预训练权重 → 替换分类头 → 设置较小学习率微调 → 在小数据集上评估；理解了预训练模型在小样本任务中的明显优势。
3. 掌握了数据预处理与网络输入的匹配方法：将 `1×28×28` 的 FashionMNIST 通过 `Resize(224)` 和 `Grayscale(3)` 转为 `3×224×224`，以适配 ResNet 预训练权重。
4. 学会了使用 `Subset` 与随机索引抽取子集来降低训练成本，并理解了小样本随机抽样对训练/测试曲线稳定性的影响。
5. 掌握了模型评估与可视化方法：利用 `torchsummary` 查看参数量与输出尺寸，绘制 Loss/Accuracy 曲线，使用 `confusion_matrix` 与 `seaborn.heatmap` 分析类别混淆，并通过控制变量对比实验验证迁移学习效果。

### 2. 实践体会

1. 本次实验在本地离线加载 FashionMNIST 和预训练权重，解决了国内网络访问海外数据源时容易出现的 `SSLEOFError`、`502 Bad Gateway`、连接被拒等问题，体会到工程实践中离线数据管理与路径配置的重要性。
2. 模型输入由 `28×28` 放大到 `224×224` 后，计算量明显增加，ResNet-18 单次前向/反向传播约需 62.79 MB 显存、总参数量约 1118 万，因此在 GPU 上训练是必要的；同时 `batch_size=16` 属于较小批量，训练过程中需要耐心等待。
3. 主实验和对比实验均只使用了 1/5 或 1/10 的数据，训练损失持续下降而测试损失存在波动，说明小样本条件下模型容易出现过拟合与评估方差；后续可通过数据增强、增大子集比例、加入权重衰减或早停策略进一步提升泛化能力。
4. 混淆矩阵显示 Shirt 与 T-shirt/top、Pullover、Coat 之间误判较多，说明仅靠灰度放大后的纹理特征对相近服饰类别区分有限；后续可考虑保留更多颜色/边缘信息、使用更大规模数据集或引入更强的骨干网络。
5. 迁移学习对比实验直观展示了预训练权重的价值：有预训练模型第一轮准确率就达到 87.3%，最终达到 91.7%；无预训练模型从 69.8% 起步，最终仅 86.8% 且波动更大。这让我对“预训练 + 微调”在小数据任务中的工程意义有了更具体的认识。
