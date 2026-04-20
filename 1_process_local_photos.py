"""
第二步：离线照片人脸提取脚本 (1000:1000 黄金数据平衡版)
功能：随机打乱图库，精准提取正负样本各 1000 张人脸。
"""
import cv2
import dlib
import os
import random
import glob

def process_photos(input_folder, student_name, max_faces=1000, size=64):
    save_path = f'./dataset/{student_name}'
    os.makedirs(save_path, exist_ok=True)

    detector = dlib.get_frontal_face_detector()

    image_paths = []
    for ext in ('*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG'):
        image_paths.extend(glob.glob(os.path.join(input_folder, ext)))

    # 全局打乱，确保无论截取多少，都能拿到各种不同的光线/人物
    random.shuffle(image_paths)

    print(f"▶️ 开始处理【{student_name}】的照片，源文件共 {len(image_paths)} 张...")

    count = 0
    for img_path in image_paths:
        if count >= max_faces:
            break

        img = cv2.imread(img_path)
        if img is None:
            continue

        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        dets = detector(gray_img, 1)

        for d in dets:
            x1 = max(d.left(), 0)
            y1 = max(d.top(), 0)
            x2 = max(d.right(), 0)
            y2 = max(d.bottom(), 0)

            face = img[y1:y2, x1:x2]
            if face.size == 0: continue

            face_resized = cv2.resize(face, (size, size))
            save_file = os.path.join(save_path, f'{count}.jpg')
            cv2.imwrite(save_file, face_resized)
            count += 1

            if count % 200 == 0:
                print(f"进度：已成功抠出 {count} 张人脸...")

            if count >= max_faces:
                break

    print(f"🎉 提取结束！【{student_name}】类别成功入库 {count} 张 64x64 人脸。\n")

if __name__ == '__main__':
    print("=== 🧠 离线人脸精细提取引擎 ===")

    # 处理自己的照片 (上限 1000 张)
    my_raw_dir = './raw_photos/my_photos'
    if os.path.exists(my_raw_dir):
        # ⚠️记得把 'zyx' 改成你的拼音名字
        process_photos(input_folder=my_raw_dir, student_name='zyx', max_faces=1000)
    else:
        print(f"未找到 {my_raw_dir} 文件夹。")

    # 处理陌生人的照片 (上限 1000 张，保证 1:1 的完美平衡)
    other_raw_dir = './raw_photos/other_photos'
    if os.path.exists(other_raw_dir):
        process_photos(input_folder=other_raw_dir, student_name='unknown', max_faces=1000)
    else:
        print(f"未找到 {other_raw_dir} 文件夹。")