"""
第一步：视频自动抽帧脚本 (修复 Windows 重复读取 Bug 版)
功能：从 raw_videos 文件夹的多个短视频中，均匀提取总计 1000 张画面。
"""
import cv2
import os
import glob

def extract_from_multiple_videos(video_dir, output_dir, total_target=1000):
    os.makedirs(output_dir, exist_ok=True)

    video_paths = []
    for ext in ('*.mp4', '*.mov', '*.avi', '*.MP4', '*.MOV'):
        video_paths.extend(glob.glob(os.path.join(video_dir, ext)))

    # ==========================================
    # 🐛 核心修复：利用 set() 剔除 Windows 系统下大小写不敏感导致的重复文件！
    # ==========================================
    # 为了防止路径分隔符 / 和 \ 混用导致无法去重，统一转换为绝对路径后再去重
    video_paths = list(set([os.path.abspath(p) for p in video_paths]))

    if not video_paths:
        print(f"❌ 错误：在 '{video_dir}' 目录下没有找到任何视频！")
        return

    print(f"=== 🚀 多场景视频抽帧矩阵 (共发现 {len(video_paths)} 个独立视频) ===")

    target_per_video = total_target // len(video_paths)
    print(f"目标总提取量: {total_target} 张 | 平均每个视频提取: {target_per_video} 张\n")

    global_count = 0

    for idx, video_path in enumerate(video_paths):
        print(f"▶️ 正在处理第 {idx+1}/{len(video_paths)} 个场景: {os.path.basename(video_path)}")
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print("  ⚠️ 无法打开此视频，自动跳过...")
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames < target_per_video:
            step = 1
            actual_target = total_frames
        else:
            step = total_frames // target_per_video
            actual_target = target_per_video

        count_this_video = 0
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % step == 0 and count_this_video < actual_target:
                # 若画面横置，取消下行注释
                # frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

                save_path = os.path.join(output_dir, f"multi_scene_{global_count:04d}.jpg")
                cv2.imwrite(save_path, frame)

                count_this_video += 1
                global_count += 1

            frame_idx += 1

        cap.release()
        print(f"  ✅ 本场景提取完成: 贡献了 {count_this_video} 张照片。")

    print(f"\n🎉 完美收工！共提取了 {global_count} 张覆盖多场景的精华照片！")

if __name__ == '__main__':
    video_folder = './raw_videos'
    output_folder = './raw_photos/my_photos'

    # 精准抽取 1000 张
    extract_from_multiple_videos(video_folder, output_folder, total_target=1000)