"""
终极优化版：包含人脸录入、双数据库结构与实时考勤的 GUI
"""
import os
import cv2
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image, ImageTk
import sqlite3
import datetime
import tkinter as tk
from tkinter import scrolledtext, messagebox, simpledialog


# ==========================================
# 1. 你的自研轻量化 CNN 模型定义
# ==========================================
# ==========================================
# 1. 你的自研轻量化 CNN 模型定义 (已修复网络结构对齐)
# ==========================================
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


# ==========================================
# 2. SQLite 关系型数据库初始化 (双表结构)
# ==========================================
def init_db():
    conn = sqlite3.connect('attendance_system.db')
    cursor = conn.cursor()
    # 表1：学生基础信息表 (用于录入)
    cursor.execute('''
                   CREATE TABLE IF NOT EXISTS students
                   (
                       id
                       INTEGER
                       PRIMARY
                       KEY
                       AUTOINCREMENT,
                       name
                       TEXT
                       UNIQUE
                       NOT
                       NULL,
                       reg_time
                       TIMESTAMP
                       DEFAULT
                       CURRENT_TIMESTAMP
                   )
                   ''')
    # 表2：考勤流水记录表 (用于打卡)
    cursor.execute('''
                   CREATE TABLE IF NOT EXISTS records
                   (
                       id
                       INTEGER
                       PRIMARY
                       KEY
                       AUTOINCREMENT,
                       name
                       TEXT
                       NOT
                       NULL,
                       time
                       TIMESTAMP
                       DEFAULT
                       CURRENT_TIMESTAMP
                   )
                   ''')
    conn.commit()
    conn.close()


# ==========================================
# 3. GUI 主系统类
# ==========================================
class OptimizedAttendanceSystem:
    def __init__(self, root):
        self.root = root
        self.root.title("基于CNN的智能课堂考勤系统 (终极版)")
        self.root.geometry("950x600")
        self.root.configure(bg="#f0f0f0")

        init_db()

        self.cap = None
        # 使用 OpenCV 快速人脸检测器提取人脸位置
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.attended_names = set()

        # 状态标志：区分当前是在“录入模式”还是“考勤模式”
        self.is_registering = False
        self.is_recognizing = False
        self.register_name = ""
        self.register_count = 0

        self.setup_ui()
        self.init_model()

    def setup_ui(self):
        # 标题栏
        title_lbl = tk.Label(self.root, text="🚀 基于轻量化卷积神经网络的课堂考勤系统", font=("微软雅黑", 18, "bold"),
                             bg="#f0f0f0", fg="#333")
        title_lbl.pack(pady=10)

        # 主体容器
        main_frame = tk.Frame(self.root, bg="#f0f0f0")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20)

        # === 左侧视频区 ===
        left_frame = tk.Frame(main_frame, bg="white", bd=2, relief=tk.GROOVE)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.video_label = tk.Label(left_frame, text="请点击下方按钮开启对应功能", bg="black", fg="white",
                                    font=("微软雅黑", 16))
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # 按钮控制区 (3个核心按钮)
        btn_frame = tk.Frame(left_frame, bg="white")
        btn_frame.pack(fill=tk.X, pady=10)

        btn_style = {"font": ("微软雅黑", 12, "bold"), "fg": "white", "width": 12, "height": 2}

        self.btn_reg = tk.Button(btn_frame, text="📸 录入人脸", bg="#FF9800", command=self.start_registration,
                                 **btn_style)
        self.btn_reg.pack(side=tk.LEFT, expand=True, padx=5)

        self.btn_start = tk.Button(btn_frame, text="▶️ 开始考勤", bg="#4CAF50", command=self.start_recognition,
                                   **btn_style)
        self.btn_start.pack(side=tk.LEFT, expand=True, padx=5)

        self.btn_stop = tk.Button(btn_frame, text="⏹️ 结束考勤", bg="#F44336", command=self.stop_all, **btn_style)
        self.btn_stop.pack(side=tk.LEFT, expand=True, padx=5)

        # === 右侧日志与状态区 ===
        right_frame = tk.Frame(main_frame, width=280, bg="#f0f0f0")
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=10)

        tk.Label(right_frame, text="📝 系统实时日志", font=("微软雅黑", 14, "bold"), bg="#f0f0f0").pack(pady=5)

        self.log_text = scrolledtext.ScrolledText(right_frame, width=30, font=("Consolas", 10))
        self.log_text.pack(fill=tk.BOTH, expand=True)
        self.log_text.config(state=tk.DISABLED)

    def init_model(self):
        # 强制 CPU 运行，保证所有电脑兼容性
        self.device = torch.device("cpu")
        self.log_message("正在加载神经网络模型...")

        try:
            checkpoint = torch.load('best_face_model.pth', map_location=self.device)
            self.class_to_idx = checkpoint['class_to_idx']
            self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
            num_classes = len(self.class_to_idx)

            self.model = LightFaceCNN(num_classes).to(self.device)
            self.model.load_state_dict(checkpoint['state_dict'])
            self.model.eval()

            self.transform = transforms.Compose([
                transforms.Resize((64, 64)),
                transforms.ToTensor(),
            ])
            self.log_message(f"✅ 模型加载成功 (共 {num_classes} 个类别)")
        except Exception as e:
            self.log_message(f"⚠️ 找不到模型文件或加载失败。请先训练模型。\n({e})")
            self.model = None

    def log_message(self, msg):
        time_str = datetime.datetime.now().strftime("%H:%M:%S")
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert(tk.END, f"[{time_str}] {msg}\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)

    # --- 核心功能 1：录入人脸 ---
    def start_registration(self):
        self.stop_all()  # 确保其他模式关闭
        name = simpledialog.askstring("录入信息", "请输入学生拼音姓名（如 zhangsan）:")
        if not name: return

        # 1. 检查并在数据库中注册学生信息
        conn = sqlite3.connect('attendance_system.db')
        cursor = conn.cursor()
        try:
            cursor.execute("INSERT INTO students (name) VALUES (?)", (name,))
            conn.commit()
            self.log_message(f"👤 学生 {name} 信息已录入数据库。")
        except sqlite3.IntegrityError:
            self.log_message(f"⚠️ 学生 {name} 已存在于数据库，将为其补充图像数据。")
        finally:
            conn.close()

        # 2. 创建数据集文件夹
        self.save_dir = os.path.join("./dataset", name)
        os.makedirs(self.save_dir, exist_ok=True)

        self.register_name = name
        self.register_count = 0
        self.is_registering = True

        self.log_message(f"准备抓拍 {name} 的人脸数据，请正视摄像头...")
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
        self.update_frame()

    # --- 核心功能 2：开始考勤 ---
    def start_recognition(self):
        if self.model is None:
            messagebox.showerror("错误", "未能加载模型，请先确认存在 best_face_model.pth 文件！")
            return

        self.stop_all()
        self.is_recognizing = True
        self.attended_names.clear()  # 清空本次已打卡记录
        self.log_message("▶️ 开始实时考勤监测...")

        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
        self.update_frame()

    # --- 核心功能 3：结束所有任务 ---
    def stop_all(self):
        self.is_registering = False
        self.is_recognizing = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.video_label.config(image='', text="摄像头已关闭", bg="black")
        self.log_message("⏹️ 系统已停止运行。")

    def record_attendance(self, name):
        if name in self.attended_names or name == 'unknown':
            return

        self.attended_names.add(name)
        conn = sqlite3.connect('attendance_system.db')
        cursor = conn.cursor()
        cursor.execute("INSERT INTO records (name) VALUES (?)", (name,))
        conn.commit()
        conn.close()
        self.log_message(f"✅ 【考勤成功】 {name}")

    # --- 视频流与核心逻辑循环 ---
    def update_frame(self):
        if self.cap is None or not self.cap.isOpened():
            return

        ret, frame = self.cap.read()
        if ret:
            # 翻转画面，符合照镜子直觉
            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

            for (x, y, w, h) in faces:
                # 提取人脸区域
                face_img = frame[y:y + h, x:x + w]

                # ==== 模式 A: 录入模式逻辑 ====
                if self.is_registering:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 165, 255), 2)  # 橙色框
                    cv2.putText(frame, f"Recording... {self.register_count}/150", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (0, 165, 255), 2)

                    # 保存图片 (模拟原本 dlib 提取画面的过程)
                    if self.register_count < 150:
                        img_path = os.path.join(self.save_dir, f"{self.register_name}_{int(time.time() * 1000)}.jpg")
                        cv2.imwrite(img_path, face_img)
                        self.register_count += 1
                        time.sleep(0.05)  # 稍微停顿，避免抓取的图片过于重复
                    else:
                        self.is_registering = False
                        self.log_message(f"🎉 {self.register_name} 的人脸数据采集完毕！")
                        self.log_message("提示：录入新人员后，请重新运行 2_train_cnn.py 以更新神经网络大脑！")
                        messagebox.showinfo("录入成功",
                                            "照片采集完成！\n请注意：若要系统能识别此人，必须退出本系统并重新运行模型训练脚本！")

                # ==== 模式 B: 考勤识别模式逻辑 ====
                elif self.is_recognizing:
                    face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(face_rgb)

                    input_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
                    with torch.no_grad():
                        outputs = self.model(input_tensor)
                        probabilities = torch.nn.functional.softmax(outputs, dim=1)
                        max_prob, predicted = torch.max(probabilities, 1)

                    prob_value = max_prob.item()
                    predicted_idx = predicted.item()
                    name = self.idx_to_class[predicted_idx]

                    if prob_value < 0.7:
                        name = "unknown"

                    color = (0, 255, 0) if name != "unknown" else (0, 0, 255)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(frame, f"{name} ({prob_value:.2f})", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color,
                                2)

                    self.record_attendance(name)

            # 将 OpenCV 画面转为 Tkinter 显示
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            imgtk = ImageTk.PhotoImage(image=img)

            self.video_label.imgtk = imgtk
            self.video_label.config(image=imgtk)

        # 维持循环，20ms刷新一次
        if self.is_registering or self.is_recognizing:
            self.root.after(20, self.update_frame)


import time  # 用于录入时的文件命名

if __name__ == '__main__':
    root = tk.Tk()
    app = OptimizedAttendanceSystem(root)
    root.mainloop()