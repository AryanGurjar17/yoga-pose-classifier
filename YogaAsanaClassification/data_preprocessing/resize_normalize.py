import os
import cv2
import numpy as np

INPUT_DIR = r"C:\Users\doodi\OneDrive\Desktop\neural_network\YogaAsanaClassification\processed_data\raw_frames"
OUTPUT_DIR = r"C:\Users\doodi\OneDrive\Desktop\neural_network\YogaAsanaClassification\processed_data\resized_frames"


output_size = (128, 128)
max_frames = 15

def load_and_process_frames(frame_dir):
    frames = sorted(os.listdir(frame_dir), key=lambda x: int(x.split(".")[0]))
    images = []

    for frame_name in frames:
        img_path = os.path.join(frame_dir, frame_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, output_size)
        img = img.astype("float32") / 255.0

        images.append(img)

    # pad/crop to max_frames
    if len(images) >= max_frames:
        images = images[:max_frames]
    else:
        pad_count = max_frames - len(images)
        images += [np.zeros((128, 128, 3), dtype=np.float32)] * pad_count

    return np.array(images)

def process_all_sequences():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for pose_class in os.listdir(INPUT_DIR):
        class_dir = os.path.join(INPUT_DIR, pose_class)

        for seq in os.listdir(class_dir):
            seq_dir = os.path.join(class_dir, seq)
            data = load_and_process_frames(seq_dir)

            out_name = f"{pose_class}_{seq}.npy"
            out_path = os.path.join(OUTPUT_DIR, out_name)
            np.save(out_path, data)

            print(f"Saved: {out_path}  shape={data.shape}")

if __name__ == "__main__":
    process_all_sequences()
