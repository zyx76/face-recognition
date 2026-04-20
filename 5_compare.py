"""
第六步：终极性能与准确率对比实验 (多轮验证 + 图表可视化版)
"""
import time
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os
import random
import warnings
import numpy as np
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ==========================================
# 🛠️ 核心修复：全自动下载并配置中文字体 (专治服务器/Colab 乱码)
# ==========================================
import urllib.request
import matplotlib.font_manager as font_manager

font_path = "SimHei.ttf"
# 如果当前目录下没有黑体文件，就自动从安全的开源库下载一个
if not os.path.exists(font_path):
    print("⏳ 正在为 Matplotlib 下载中文字体环境，请稍候...")
    font_url = "https://github.com/StellarCN/scp_zh/raw/master/fonts/SimHei.ttf"
    urllib.request.urlretrieve(font_url, font_path)
    print("✅ 字体下载完成！")

# 强制注册并使用刚刚下载的字体
font_manager.fontManager.addfont(font_path)
plt.rcParams['font.sans-serif'] = ['SimHei'] # 指定字体
plt.rcParams['axes.unicode_minus'] = False   # 解决负号 '-' 显示为方块的问题
# ==========================================
# 1. 自研轻量化 CNN 模型定义
class LightFaceCNN(nn.Module):
    def __init__(self, num_classes):
        super(LightFaceCNN, self).__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2), nn.Dropout(0.25))
        self.conv2 = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2), nn.Dropout(0.25))
        self.conv3 = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2), nn.Dropout(0.25))
        self.fc = nn.Sequential(nn.Linear(64 * 8 * 8, 512), nn.ReLU(), nn.Dropout(0.5), nn.Linear(512, num_classes))

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

def test_pytorch_model(dataset_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load('best_face_model.pth', map_location=device)
    model = LightFaceCNN(len(checkpoint['class_to_idx'])).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()

    transform = transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor()])
    test_dataset = datasets.ImageFolder(root=dataset_path, transform=transform)

    # 每次调用都打乱数据，保证多次测试的随机性
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=True)

    correct = 0
    total = min(100, len(test_dataset))

    start_time = time.time()
    with torch.no_grad():
        for i, (inputs, labels) in enumerate(test_loader):
            if i >= total: break
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == labels).sum().item()
    end_time = time.time()

    acc = (correct / total) * 100
    avg_time_ms = ((end_time - start_time) / total) * 1000
    fps = 1000 / avg_time_ms if avg_time_ms > 0 else 0
    return acc, fps

def test_face_recognition(dataset_path):
    try:
        import face_recognition

        known_encodings = []
        known_names = []
        classes = os.listdir(dataset_path)

        for cls_name in classes:
            cls_dir = os.path.join(dataset_path, cls_name)
            if not os.path.isdir(cls_dir): continue

            files = [f for f in os.listdir(cls_dir) if f.endswith('.jpg') or f.endswith('.png')]
            if not files: continue

            img = face_recognition.load_image_file(os.path.join(cls_dir, files[0]))
            encodings = face_recognition.face_encodings(img, known_face_locations=[(0, 64, 64, 0)])
            if encodings:
                known_encodings.append(encodings[0])
                known_names.append(cls_name)

        correct = 0
        total = 0
        max_tests = 100

        start_time = time.time()
        for cls_name in classes:
            cls_dir = os.path.join(dataset_path, cls_name)
            if not os.path.isdir(cls_dir): continue

            files = [f for f in os.listdir(cls_dir) if f.endswith('.jpg') or f.endswith('.png')]
            # 随机打乱测试图片，确保每轮测试样本不同
            random.shuffle(files)

            for img_name in files[1:20]:
                if total >= max_tests: break
                img = face_recognition.load_image_file(os.path.join(cls_dir, img_name))

                encodings = face_recognition.face_encodings(img, known_face_locations=[(0, 64, 64, 0)])
                if encodings:
                    matches = face_recognition.compare_faces(known_encodings, encodings[0])
                    face_distances = face_recognition.face_distance(known_encodings, encodings[0])
                    if len(face_distances) > 0:
                        best_match_index = np.argmin(face_distances)
                        if matches[best_match_index]:
                            if known_names[best_match_index] == cls_name:
                                correct += 1
                total += 1
        end_time = time.time()

        acc = (correct / total) * 100 if total > 0 else 0
        avg_time_ms = ((end_time - start_time) / total) * 1000 if total > 0 else 0
        fps = 1000 / avg_time_ms if avg_time_ms > 0 else 0
        return acc, fps, "成功"

    except Exception as e:
        return 0, 0, f"崩溃报错: {str(e)}"

def plot_results(cnn_accs, fr_accs, cnn_fpss, fr_fpss, num_runs):
    # 计算均值
    avg_cnn_acc, avg_fr_acc = np.mean(cnn_accs), np.mean(fr_accs)
    avg_cnn_fps, avg_fr_fps = np.mean(cnn_fpss), np.mean(fr_fpss)

    # 创建 1x2 的图表布局
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f'自研 CNN vs 传统库 (基于 {num_runs} 轮交叉验证)', fontsize=16, fontweight='bold')

    # 颜色配置
    colors = ['#2196F3', '#FF9800']
    labels = ['自研 CNN (PyTorch)', 'face_recognition 库']

    # --- 图表 1：准确率对比 ---
    bars1 = ax1.bar(labels, [avg_cnn_acc, avg_fr_acc], color=colors, width=0.5)
    ax1.set_title('平均识别准确率对比 (%)', fontsize=14)
    ax1.set_ylim(0, 110) # 留出顶部空间显示数值
    ax1.set_ylabel('准确率 (%)', fontsize=12)
    ax1.grid(axis='y', linestyle='--', alpha=0.7)

    # 在柱子上显示具体数值
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, yval + 1.5, f'{yval:.2f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')

    # --- 图表 2：FPS对比 ---
    bars2 = ax2.bar(labels, [avg_cnn_fps, avg_fr_fps], color=colors, width=0.5)
    ax2.set_title('平均实时处理速度对比 (FPS)', fontsize=14)
    ax2.set_ylabel('帧/秒 (FPS)', fontsize=12)

    # 动态设置 Y 轴高度以适应数值
    max_fps = max(avg_cnn_fps, avg_fr_fps)
    ax2.set_ylim(0, max_fps * 1.2)
    ax2.grid(axis='y', linestyle='--', alpha=0.7)

    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2, yval + (max_fps*0.02), f'{yval:.1f} FPS', ha='center', va='bottom', fontsize=12, fontweight='bold')

    # 调整布局并展示
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    # 保存图片到本地
    save_path = 'performance_comparison_chart.png'
    plt.savefig(save_path, dpi=300)
    print(f"\n[!] 图表已保存至当前目录: {save_path}")

    # 弹出窗口显示
    plt.show()


if __name__ == '__main__':
    dataset_dir = './dataset'
    num_runs = 5 # 设置测试轮数

    cnn_acc_list, cnn_fps_list = [], []
    fr_acc_list, fr_fps_list = [], []

    print(f"🚀 开始执行严谨的多轮交叉评估 (总共 {num_runs} 轮)...\n")

    for r in range(num_runs):
        print(f"👉 正在执行第 {r+1}/{num_runs} 轮测试...")

        cnn_acc, cnn_fps = test_pytorch_model(dataset_dir)
        fr_acc, fr_fps, fr_status = test_face_recognition(dataset_dir)

        cnn_acc_list.append(cnn_acc)
        cnn_fps_list.append(cnn_fps)

        if fr_status == "成功":
            fr_acc_list.append(fr_acc)
            fr_fps_list.append(fr_fps)
        else:
            print(f"    [警告] face_recognition 库第 {r+1} 轮测试异常: {fr_status}")
            fr_acc_list.append(0)
            fr_fps_list.append(0)

        print(f"    当前轮次结果 -> CNN准确率: {cnn_acc:.2f}% | FR库准确率: {fr_acc:.2f}%")

    # 调用绘图函数
    plot_results(cnn_acc_list, fr_acc_list, cnn_fps_list, fr_fps_list, num_runs)