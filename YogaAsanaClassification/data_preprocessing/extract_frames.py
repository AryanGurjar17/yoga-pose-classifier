import cv2
import os
from pathlib import Path

INPUT_DIR = r"C:\Users\doodi\OneDrive\Desktop\neural_network\YogaAsanaClassification\dataset"
OUTPUT_DIR = r"C:\Users\doodi\OneDrive\Desktop\neural_network\YogaAsanaClassification\processed_data\raw_frames"


def extract_frames_from_video(video_path, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)

    frame_count = 0
    while True:
        success, frame = cap.read()
        if not success:
            break

        frame_path = os.path.join(save_dir, f"{frame_count}.jpg")
        cv2.imwrite(frame_path, frame)
        frame_count += 1

    cap.release()
    print(f"Extracted {frame_count} frames → {save_dir}")

def process_all_videos():
    for pose_class in os.listdir(INPUT_DIR):
        class_dir = os.path.join(INPUT_DIR, pose_class)
        if not os.path.isdir(class_dir):
            continue

        for video_file in os.listdir(class_dir):
            if not video_file.lower().endswith((".mp4", ".avi", ".mov")):
                continue

            video_path = os.path.join(class_dir, video_file)
            output_subdir = os.path.join(OUTPUT_DIR, pose_class, video_file.split('.')[0])

            extract_frames_from_video(video_path, output_subdir)

if __name__ == "__main__":
    process_all_videos()
