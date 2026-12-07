import numpy as np
import cv2

def extract_features(image, max_keypoints=500):

    # ensure grayscale uint8 image
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    sift = cv2.SIFT_create(nfeatures=max_keypoints)
    keypoints, descriptors = sift.detectAndCompute(image, None)

    return keypoints, descriptors


