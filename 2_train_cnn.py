"""
第三步：轻量化 CNN 模型训练脚本 (工业级高精度重构版)
功能：引入极端数据增强与严格的数据集隔离策略，冲击极限识别准确率！
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import os
import random

# 1. 定义卷积神经网络
class LightFaceCNN(nn.Module):
    def __init__(self, num_classes):
        super(LightFaceCNN, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25)
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 8 * 8, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

def train_model():
    dataset_path = './dataset'

    # ==========================================
    # 2. 【核心升级】双通道数据预处理流水线
    # ==========================================
    # 训练集专属：疯狂魔改增强流，逼迫模型学习绝对核心的人脸特征
    train_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.RandomHorizontalFlip(p=0.5), # 50%概率镜像
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1), # 疯狂改变光线
        transforms.RandomRotation(degrees=15), # 模拟歪头
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)), # 模拟镜头远近偏移
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1), ratio=(0.3, 3.3), value=0) # 模拟局部遮挡(戴口罩/眼镜)
    ])

    # 测试/验证集专属：纯净流，真实评估模型水平
    test_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor()
    ])

    # ==========================================
    # 3. 严格的数据集隔离与索引划分
    # ==========================================
    # 先读取目录结构获取类别信息
    temp_dataset = datasets.ImageFolder(root=dataset_path)
    num_classes = len(temp_dataset.classes)
    class_to_idx = temp_dataset.class_to_idx
    print(f"检测到 {num_classes} 个类别: {temp_dataset.classes}")

    # 生成随机打乱的索引
    num_data = len(temp_dataset)
    indices = list(range(num_data))
    random.shuffle(indices)
    split = int(0.2 * num_data) # 20% 作为测试集

    train_idx, test_idx = indices[split:], indices[:split]

    # 分别挂载不同的 transform (极其关键的一步)
    train_dataset = Subset(datasets.ImageFolder(dataset_path, transform=train_transform), train_idx)
    test_dataset = Subset(datasets.ImageFolder(dataset_path, transform=test_transform), test_idx)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    print(f"数据装载完毕: 训练集 {len(train_idx)} 张图 (含疯狂增强), 测试集 {len(test_idx)} 张图 (纯净).")

    # ==========================================
    # 4. 初始化模型
    # ==========================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前使用的计算设备: {device}")

    model = LightFaceCNN(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 增加 Epochs 到 40，因为数据增强变得极其复杂，模型需要更多时间去收敛
    epochs = 40
    best_acc = 0.0

    print("\n🚀 开始炼丹...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        # 在纯净的测试集上进行“期末考试”
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        acc = 100 * correct / total
        print(f"Epoch [{epoch + 1}/{epochs}] - Loss: {running_loss / len(train_loader):.4f} - Test Accuracy: {acc:.2f}%")

        if acc > best_acc:
            best_acc = acc
            # 保存权重的同时，把类别字典也保存进去
            checkpoint = {
                'class_to_idx': class_to_idx,
                'state_dict': model.state_dict()
            }
            torch.save(checkpoint, 'best_face_model.pth')
            print("  --> 🌟 精度突破，模型已自动保存！")

    print(f"\n🎉 训练彻底完成！在极其严苛的测试下，最高测试准确率锁定在: {best_acc:.2f}%")
    print("模型权重及类别映射已保存为 'best_face_model.pth'")

if __name__ == '__main__':
    train_model()