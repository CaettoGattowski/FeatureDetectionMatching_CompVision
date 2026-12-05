import cv2

def extract_features(image, max_keypoints=500):

    # create SIFT detector
    sift = cv2.SIFT_create(nfeatures=max_keypoints)

    # detect keypoints and calculate descriptors
    keypoints, descriptors = sift.detectAndCompute(image, None)

    return keypoints, descriptors


