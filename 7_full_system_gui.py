"""
第九版：真·商业级智能考勤系统 (缺勤结算版)
新增功能：停止考勤时，自动对比数据库总名单，输出缺勤/未签到人员报告。
"""
import os
import cv2
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image, ImageTk
import sqlite3
import datetime
import shutil
import threading
import subprocess
import sys
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, simpledialog

# ==========================================
# 1. 自研轻量化 CNN 模型定义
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

def init_db():
    conn = sqlite3.connect('attendance_system.db')
    cursor = conn.cursor()
    cursor.execute('''CREATE TABLE IF NOT EXISTS students (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL, reg_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS records (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, time TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
    conn.commit()
    conn.close()

# ==========================================
# 2. GUI 主系统类
# ==========================================
class UltimateAttendanceSystem:
    def __init__(self, root):
        self.root = root
        self.root.title("智能课堂考勤系统 (缺勤结算旗舰版)")
        self.root.geometry("1150x650")
        self.root.configure(bg="#f0f0f0")

        init_db()

        self.cap = None
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.attended_names = set() # 核心：当前考勤周期内已打卡的人员

        self.is_registering = False
        self.is_recognizing = False
        self.register_name = ""
        self.register_count = 0
        self.RECORD_LIMIT = 150

        self.setup_ui()
        self.init_model()

    def setup_ui(self):
        title_lbl = tk.Label(self.root, text="🚀 智能课堂考勤系统 - 主控台", font=("微软雅黑", 18, "bold"), bg="#f0f0f0", fg="#333")
        title_lbl.pack(pady=10)

        main_frame = tk.Frame(self.root, bg="#f0f0f0")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20)

        left_frame = tk.Frame(main_frame, bg="white", bd=2, relief=tk.GROOVE)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.video_label = tk.Label(left_frame, text="摄像头待命", bg="black", fg="white", font=("微软雅黑", 16))
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        btn_frame = tk.Frame(left_frame, bg="white")
        btn_frame.pack(fill=tk.X, pady=10)

        btn_style = {"font": ("微软雅黑", 10, "bold"), "fg": "white", "height": 2}

        self.btn_reg = tk.Button(btn_frame, text="📸 录入新生", bg="#FF9800", command=self.start_registration, **btn_style)
        self.btn_reg.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=3)

        self.btn_start = tk.Button(btn_frame, text="▶️ 开始考勤", bg="#4CAF50", command=self.start_recognition, **btn_style)
        self.btn_start.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=3)

        self.btn_stop = tk.Button(btn_frame, text="⏹️ 结束监测", bg="#F44336", command=self.stop_all, **btn_style)
        self.btn_stop.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=3)

        self.btn_manage = tk.Button(btn_frame, text="👥 后台管理", bg="#2196F3", command=self.open_management_window, **btn_style)
        self.btn_manage.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=3)

        self.btn_train = tk.Button(btn_frame, text="⚙️ 训练大脑", bg="#9C27B0", command=self.start_background_training, **btn_style)
        self.btn_train.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=3)

        right_frame = tk.Frame(main_frame, width=320, bg="#f0f0f0")
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=10)

        tk.Label(right_frame, text="📝 系统运行日志", font=("微软雅黑", 14, "bold"), bg="#f0f0f0").pack(pady=5)
        self.log_text = scrolledtext.ScrolledText(right_frame, width=38, font=("Consolas", 9))
        self.log_text.pack(fill=tk.BOTH, expand=True)
        self.log_text.config(state=tk.DISABLED)

    def init_model(self):
        self.device = torch.device("cpu")
        self.log_message("🔄 正在加载神经网络大脑...")
        try:
            checkpoint = torch.load('best_face_model.pth', map_location=self.device)
            self.class_to_idx = checkpoint['class_to_idx']
            self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
            num_classes = len(self.class_to_idx)

            self.model = LightFaceCNN(num_classes).to(self.device)
            self.model.load_state_dict(checkpoint['state_dict'])
            self.model.eval()

            self.transform = transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor()])
            self.log_message(f"✅ 模型热加载成功 (共掌握 {num_classes} 个面孔)！系统已就绪。")
        except Exception as e:
            self.log_message("⚠️ 未找到模型文件，请先点击【训练大脑】进行首次初始化。")
            self.model = None

    def log_message(self, msg):
        time_str = datetime.datetime.now().strftime("%H:%M:%S")
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert(tk.END, f"[{time_str}] {msg}\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)

    # ==========================================
    # ★ 新增：考勤报告生成模块 ★
    # ==========================================
    def generate_attendance_report(self):
        # 1. 连接数据库，查出所有学生的姓名集合
        conn = sqlite3.connect('attendance_system.db')
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM students")
        # unknown 是系统内置的陌生人类别，不应该算在班级名单里，需要剔除
        all_students = set(row[0] for row in cursor.fetchall() if row[0] != 'unknown')
        conn.close()

        # 2. 集合相减，得出未到人员
        # 注意：同样要剔除打卡记录里的 unknown
        valid_attended = set(name for name in self.attended_names if name != 'unknown')
        absentees = all_students - valid_attended

        # 3. 生成报告文案
        total_count = len(all_students)
        attended_count = len(valid_attended)
        absent_count = len(absentees)

        report_msg = f"本次考勤结束！\n应到：{total_count} 人\n实到：{attended_count} 人\n未到：{absent_count} 人\n\n"

        if absent_count > 0:
            report_msg += "【缺勤名单】:\n" + "，".join(absentees)
        else:
            report_msg += "🎉 太棒了，全员到齐！"

        # 4. 打印到日志并弹窗提醒
        self.log_message("="*30)
        self.log_message("📊 自动考勤结算报告：")
        self.log_message(f"实到: {attended_count} | 缺勤: {absent_count}")
        if absent_count > 0:
            self.log_message(f"抓出缺勤者: {', '.join(absentees)}")
        self.log_message("="*30)

        messagebox.showinfo("考勤结算报告", report_msg)

    # ==========================================
    # 其他核心模块
    # ==========================================
    def start_background_training(self):
        self.stop_all()
        if not os.path.exists("./dataset") or len(os.listdir("./dataset")) < 2:
            messagebox.showerror("数据不足", "图库中必须至少有2个不同的人（比如你自己和unknown）才能启动训练！")
            return

        self.btn_train.config(state=tk.DISABLED, text="🚀 正在炼丹...")
        self.log_message("="*30)
        self.log_message("⚙️ 已启动异步训练引擎！界面正常运行，绝不卡顿。")
        self.log_message("👉 请留意此处的实时训练报告...")
        threading.Thread(target=self._run_training_process, daemon=True).start()

    def _run_training_process(self):
        try:
            process = subprocess.Popen(
                [sys.executable, '2_train_cnn.py'],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace'
            )
            for line in process.stdout:
                clean_line = line.strip()
                if clean_line: self.root.after(0, self.log_message, f"  >> {clean_line}")
            process.wait()
            if process.returncode == 0:
                self.root.after(0, self.log_message, "🎉 后台训练完美收官！")
                self.root.after(0, self.init_model)
                self.root.after(0, lambda: messagebox.showinfo("升级成功", "最强神经大脑已自动加载！现在可直接开始考勤。"))
            else:
                self.root.after(0, self.log_message, "❌ 训练进程异常中断，请检查报错。")
        except Exception as e:
            self.root.after(0, self.log_message, f"❌ 无法启动训练器: {e}")
        finally:
            self.root.after(0, lambda: self.btn_train.config(state=tk.NORMAL, text="⚙️ 训练大脑"))

    def open_management_window(self):
        self.stop_all()
        self.manage_win = tk.Toplevel(self.root)
        self.manage_win.title("后台管理 - 学生信息数据库")
        self.manage_win.geometry("650x400")

        columns = ("ID", "姓名", "录入时间")
        self.tree = ttk.Treeview(self.manage_win, columns=columns, show="headings")
        self.tree.heading("ID", text="系统编号"); self.tree.column("ID", width=80, anchor=tk.CENTER)
        self.tree.heading("姓名", text="学生姓名"); self.tree.column("姓名", width=150, anchor=tk.CENTER)
        self.tree.heading("录入时间", text="首次建档时间"); self.tree.column("录入时间", width=200, anchor=tk.CENTER)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.refresh_tree()

        op_frame = tk.Frame(self.manage_win)
        op_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=10, pady=20)
        ttk.Button(op_frame, text="✏️ 修改姓名", command=self.edit_student_name).pack(fill=tk.X, pady=10)
        ttk.Button(op_frame, text="📸 重新录入面部", command=self.rerecord_face).pack(fill=tk.X, pady=10)
        tk.Button(op_frame, text="🗑️ 删除该生记录", bg="red", fg="white", command=self.delete_student).pack(fill=tk.X, pady=10, ipady=5)

    def refresh_tree(self):
        for row in self.tree.get_children(): self.tree.delete(row)
        conn = sqlite3.connect('attendance_system.db')
        for row in conn.cursor().execute("SELECT * FROM students").fetchall():
            self.tree.insert("", tk.END, values=row)
        conn.close()

    def edit_student_name(self):
        selected = self.tree.selection()
        if not selected: return messagebox.showwarning("提示", "请选中一名学生！")
        stu_id, old_name, _ = self.tree.item(selected[0])['values']
        new_name = simpledialog.askstring("修改", f"新姓名:")
        if not new_name or new_name == old_name: return
        old_path, new_path = os.path.join("./dataset", old_name), os.path.join("./dataset", new_name)
        if os.path.exists(new_path): return messagebox.showerror("错误", "姓名已存在！")
        if os.path.exists(old_path): os.rename(old_path, new_path)
        conn = sqlite3.connect('attendance_system.db'); cursor = conn.cursor()
        cursor.execute("UPDATE students SET name=? WHERE id=?", (new_name, stu_id)); conn.commit(); conn.close()
        self.refresh_tree(); self.log_message(f"🔄 {old_name} 更名为 {new_name}。请记得点击【训练大脑】更新认知！")

    def rerecord_face(self):
        selected = self.tree.selection()
        if not selected: return
        _, name, _ = self.tree.item(selected[0])['values']
        if messagebox.askyesno("警告", f"将覆盖 {name} 的照片，继续？"):
            folder = os.path.join("./dataset", name)
            if os.path.exists(folder): shutil.rmtree(folder)
            os.makedirs(folder, exist_ok=True)
            self.manage_win.destroy()
            self.register_name = name; self.register_count = 0; self.is_registering = True
            if self.cap is None: self.cap = cv2.VideoCapture(0)
            self.update_frame()

    def delete_student(self):
        selected = self.tree.selection()
        if not selected: return
        stu_id, name, _ = self.tree.item(selected[0])['values']
        if messagebox.askyesno("危险", f"彻底开除 {name}？"):
            folder = os.path.join("./dataset", name)
            if os.path.exists(folder): shutil.rmtree(folder)
            conn = sqlite3.connect('attendance_system.db'); cursor = conn.cursor()
            cursor.execute("DELETE FROM students WHERE id=?", (stu_id,)); conn.commit(); conn.close()
            self.refresh_tree(); self.log_message(f"🗑️ {name} 数据已销毁。")

    def start_registration(self):
        self.stop_all()
        name = simpledialog.askstring("建档", "新生拼音姓名:")
        if not name: return
        conn = sqlite3.connect('attendance_system.db')
        try: conn.cursor().execute("INSERT INTO students (name) VALUES (?)", (name,)); conn.commit()
        except: pass
        finally: conn.close()
        self.save_dir = os.path.join("./dataset", name)
        os.makedirs(self.save_dir, exist_ok=True)
        self.register_name = name; self.register_count = 0; self.is_registering = True
        if self.cap is None: self.cap = cv2.VideoCapture(0)
        self.update_frame()

    def start_recognition(self):
        if self.model is None: return messagebox.showerror("缺失", "请先点击【训练大脑】！")
        self.stop_all()
        self.is_recognizing = True
        self.attended_names.clear() # 每次重新点击开始考勤，都会清空上次的记录，开始全新的一堂课
        self.log_message("▶️ 考勤引擎已启动...")
        if self.cap is None: self.cap = cv2.VideoCapture(0)
        self.update_frame()

    def stop_all(self):
        # 核心修改：判断是不是刚从“正在考勤”状态退出来，如果是，说明这节课下课了，要结账了！
        was_recognizing = self.is_recognizing

        self.is_registering = False
        self.is_recognizing = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.video_label.config(image='', text="系统待命", bg="black")

        # 触发自动考勤结算报告
        if was_recognizing:
            self.generate_attendance_report()

    def record_attendance(self, name):
        if name in self.attended_names or name == 'unknown': return
        self.attended_names.add(name)
        conn = sqlite3.connect('attendance_system.db'); cursor = conn.cursor()
        cursor.execute("INSERT INTO records (name) VALUES (?)", (name,)); conn.commit(); conn.close()
        self.log_message(f"✅ 【打卡成功】 {name}")

    def update_frame(self):
        import time
        if self.cap is None or not self.cap.isOpened(): return
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
            for (x, y, w, h) in faces:
                face_img = frame[y:y+h, x:x+w]
                if self.is_registering:
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 165, 255), 2)
                    cv2.putText(frame, f"Rec: {self.register_count}/{self.RECORD_LIMIT}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                    if self.register_count < self.RECORD_LIMIT:
                        cv2.imwrite(os.path.join(self.save_dir, f"{self.register_name}_{int(time.time()*1000)}.jpg"), face_img)
                        self.register_count += 1; time.sleep(0.03)
                    else:
                        self.is_registering = False
                        self.log_message(f"🎉 {self.register_name} 采集完毕。👉 请点击【训练大脑】使其生效！")
                        messagebox.showinfo("采集完成", "数据采集完毕！\n您可以直接点击面板上的【训练大脑】进行更新，无需退出程序！")
                elif self.is_recognizing:
                    face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                    input_tensor = self.transform(Image.fromarray(face_rgb)).unsqueeze(0).to(self.device)
                    with torch.no_grad():
                        outputs = self.model(input_tensor)
                        max_prob, predicted = torch.max(torch.nn.functional.softmax(outputs, dim=1), 1)
                    prob = max_prob.item()
                    name = self.idx_to_class[predicted.item()] if prob >= 0.7 else "unknown"
                    color = (0, 255, 0) if name != "unknown" else (0, 0, 255)
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    cv2.putText(frame, f"{name} ({prob:.2f})", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                    self.record_attendance(name)
            imgtk = ImageTk.PhotoImage(image=Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            self.video_label.imgtk = imgtk; self.video_label.config(image=imgtk)
        if self.is_registering or self.is_recognizing: self.root.after(20, self.update_frame)

if __name__ == '__main__':
    root = tk.Tk()
    app = UltimateAttendanceSystem(root)
    root.mainloop()