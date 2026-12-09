import numpy as np
from scipy import ndimage
import cv2

from src.part3.harris import compute_harris_response

def detect_harris_keypoints(image, max_keypoints=500, threshold=0.01, nms_size=5):
    # 500 max keypoints for number of corners
    # 0.01 threshold, we keep on 1% of the max positive response
    # nms_size 5 max neighbourhood for NMS(Non-Maximum-Suppresion)

    # compute harris response
    response = compute_harris_response(image)

    # thresholding
    threshold_value = threshold * response.max()
    threshold_mask = response > threshold_value

    # Non Maximum Suppression(NMS)
    local_maximum = ndimage.maximum_filter(response, size=nms_size, mode="reflect")

    nms_mask = response == local_maximum

    # combine masks
    keypoint_mask = threshold_mask & nms_mask

    # get coordinates of detected corners
    y_coords, x_coords = np.where(keypoint_mask)

    # get Harris responses
    scores = response[y_coords, x_coords]

    # ensure scores is always an 1D array
    scores = np.atleast_1d(scores)

    # sort scores in descending order
    indices = np.argsort(scores)[::-1]

    # keep at most max_keypoints
    indices = indices[:max_keypoints]

    keypoints = []

    for idx in indices:
        x = int(x_coords[idx])
        y = int(y_coords[idx])
        score = float(scores[idx])

        keypoint = cv2.KeyPoint(float(x), float(y), 3.0, -1, score)

        keypoints.append(keypoint)
    
    return keypoints, response

