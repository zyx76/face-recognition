"""
第四、五步：实时课堂考勤系统 GUI 与 数据库模块 (Tkinter 终极稳定版)
功能：加载 PyTorch 模型，打通摄像头进行实时人脸检测与推理，并将考勤记录持久化到 SQLite 数据库中。
"""
import cv2
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image, ImageTk
import sqlite3
import datetime
import tkinter as tk
from tkinter import scrolledtext

# 1. 引入与训练时完全一致的轻量化 CNN 模型结构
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
        x = self.fc(x)
        return x

# 2. SQLite 数据库初始化
def init_db():
    conn = sqlite3.connect('attendance.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            time TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

# 3. 考勤系统主界面类 (基于 Tkinter，告别 DLL 报错)
class AttendanceSystem:
    def __init__(self, root):
        self.root = root
        self.root.title("基于CNN的实时课堂考勤系统")
        self.root.geometry("900x550")

        self.init_model()
        init_db()

        self.cap = None
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.attended_names = set()

        # --- 界面布局 ---
        # 左侧视频区
        self.left_frame = tk.Frame(root, width=640, height=530)
        self.left_frame.pack(side=tk.LEFT, padx=10, pady=10)

        self.video_label = tk.Label(self.left_frame, text="请开启摄像头", bg="black", fg="white", font=("Arial", 16))
        self.video_label.place(x=0, y=0, width=640, height=480)

        self.btn_frame = tk.Frame(self.left_frame)
        self.btn_frame.place(x=0, y=490, width=640, height=40)

        self.btn_start = tk.Button(self.btn_frame, text="开启考勤", font=("Arial", 12), command=self.start_camera)
        self.btn_start.pack(side=tk.LEFT, expand=True, fill=tk.BOTH, padx=5)

        self.btn_stop = tk.Button(self.btn_frame, text="结束考勤", font=("Arial", 12), command=self.stop_camera)
        self.btn_stop.pack(side=tk.LEFT, expand=True, fill=tk.BOTH, padx=5)

        # 右侧日志区
        self.right_frame = tk.Frame(root, width=240, height=530)
        self.right_frame.pack(side=tk.RIGHT, padx=10, pady=10, fill=tk.Y)

        tk.Label(self.right_frame, text="实时打卡记录:", font=("Arial", 14, "bold")).pack(anchor=tk.W, pady=5)
        self.log_text = scrolledtext.ScrolledText(self.right_frame, width=25, height=25, font=("Arial", 12))
        self.log_text.pack(fill=tk.BOTH, expand=True)
        self.log_text.config(state=tk.DISABLED)

    def init_model(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"正在加载模型到 {self.device}...")

        checkpoint = torch.load('best_face_model.pth', map_location=self.device)
        class_to_idx = checkpoint['class_to_idx']
        self.idx_to_class = {v: k for k, v in class_to_idx.items()}
        num_classes = len(class_to_idx)

        self.model = LightFaceCNN(num_classes).to(self.device)
        self.model.load_state_dict(checkpoint['state_dict'])
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ])

    def log_message(self, msg):
        time_str = datetime.datetime.now().strftime("%H:%M:%S")
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert(tk.END, f"[{time_str}]\n{msg}\n\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)

    def start_camera(self):
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
        self.log_message("系统启动，摄像头已开启...")
        self.update_frame()

    def stop_camera(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.video_label.config(image='', text="摄像头已关闭", bg="black")
        self.log_message("考勤结束。")

    def record_attendance(self, name):
        if name in self.attended_names or name == 'unknown':
            return

        self.attended_names.add(name)
        conn = sqlite3.connect('attendance.db')
        cursor = conn.cursor()
        cursor.execute("INSERT INTO records (name) VALUES (?)", (name,))
        conn.commit()
        conn.close()
        self.log_message(f"✅ 签到成功: {name}")

    def update_frame(self):
        if self.cap is None:
            return

        ret, frame = self.cap.read()
        if ret:
            # OpenCV 人脸检测
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

            for (x, y, w, h) in faces:
                face_img = frame[y:y+h, x:x+w]
                face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(face_rgb)

                # 模型推理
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
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, f"{name} ({prob_value:.2f})", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                self.record_attendance(name)

            # 将 OpenCV 画面转为 Tkinter 可用的格式
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            imgtk = ImageTk.PhotoImage(image=img)

            self.video_label.imgtk = imgtk
            self.video_label.config(image=imgtk)

        # 每 30 毫秒调用一次自己，形成视频流
        self.root.after(30, self.update_frame)

if __name__ == '__main__':
    root = tk.Tk()
    app = AttendanceSystem(root)
    root.mainloop()