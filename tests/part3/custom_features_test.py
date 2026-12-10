
import cv2

from src.part3.custom_features import extract_custom_features

image = cv2.imread("data/hpatches-sequences-release/i_boutique/1.ppm",cv2.IMREAD_GRAYSCALE)

keypoints, descriptors = extract_custom_features(image, max_keypoints=500, patch_size=7)

print("Keypoints:", len(keypoints))
print("Descriptors shape:", descriptors.shape)
print("Descriptor dtype:", descriptors.dtype)
