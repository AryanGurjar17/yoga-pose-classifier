import os
import numpy as np
import json
from sklearn.model_selection import train_test_split

INPUT_DIR = r"C:\Users\doodi\OneDrive\Desktop\neural_network\YogaAsanaClassification\processed_data\resized_frames"
OUTPUT_DIR = r"C:\Users\doodi\OneDrive\Desktop\neural_network\YogaAsanaClassification\processed_data\final_dataset"

def load_sequences():
    data = []
    labels = []
    classes = set()

    for file in os.listdir(INPUT_DIR):
        if file.endswith(".npy"):
            class_name = file.split("_")[0]
            classes.add(class_name)

    class_list = sorted(list(classes))
    label_map = {cls: i for i, cls in enumerate(class_list)}
    print("Label Map:", label_map)

    for file in os.listdir(INPUT_DIR):
        if file.endswith(".npy"):
            class_name = file.split("_")[0]
            label = label_map[class_name]
            arr = np.load(os.path.join(INPUT_DIR, file))

            data.append(arr)
            labels.append(label)

    return np.array(data), np.array(labels), label_map

def split_and_save():
    X, y, label_map = load_sequences()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    np.save("train_data.npy", X_train)
    np.save("train_labels.npy", y_train)
    np.save("test_data.npy", X_test)
    np.save("test_labels.npy", y_test)

    json.dump(label_map, open("label_map.json", "w"))

    print("✔ Dataset split complete")
    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)

if __name__ == "__main__":
    split_and_save()


