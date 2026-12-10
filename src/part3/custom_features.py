from src.part3.detector import detect_harris_keypoints
from src.part3.descriptor import compute_patch_descriptors

def extract_custom_features(image, max_keypoints=500, patch_size=7):
    keypoints, response = detect_harris_keypoints(image, max_keypoints=max_keypoints)

    descriptors = compute_patch_descriptors(image, keypoints, patch_size=patch_size)

    return keypoints, descriptors