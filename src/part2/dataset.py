from pathlib import Path
import cv2
import random

DATASET_PATH = Path("data/hpatches-sequences-release")

def load_sequences():
    sequences = []

    for folder in sorted (DATASET_PATH.iterdir()):
        if not folder.is_dir():
            continue

        if not (folder.name.startswith("i_") or folder.name.startswith("v_")):
            continue

        images = []

        for image_number in range(1, 7):
            image_path = folder / f"{image_number}.ppm"
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

            if image is None:
                raise FileNotFoundError(image_path)

            images.append(image)
        
        sequences.append({
            "name": folder.name,
            "type": "illumination" if folder.name.startswith("i_")
                    else "viewpoint",
            "images": images
        })

    return sequences

    