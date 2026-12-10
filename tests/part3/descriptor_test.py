
import cv2
import numpy as np

from src.part3.detector import detect_harris_keypoints
from src.part3.descriptor import compute_patch_descriptors


image = cv2.imread("data/hpatches-sequences-release/i_boutique/1.ppm",cv2.IMREAD_GRAYSCALE)

# Detect Harris keypoints
keypoints, response = detect_harris_keypoints(image, max_keypoints=500, threshold=0.01, nms_size=5)

# Compute custom descriptors
descriptors = compute_patch_descriptors(image, keypoints, patch_size=11)

print("Number of keypoints:", len(keypoints))
print("Descriptor shape:", descriptors.shape)
print("Descriptor dtype:", descriptors.dtype)

# Check descriptor normalization
print("First descriptor mean:", descriptors[0].mean())
print("First descriptor std:", descriptors[0].std())

# Check all descriptors
means = descriptors.mean(axis=1)
stds = descriptors.std(axis=1)

print("Average descriptor mean:", means.mean())
print("Average descriptor std:", stds.mean())
