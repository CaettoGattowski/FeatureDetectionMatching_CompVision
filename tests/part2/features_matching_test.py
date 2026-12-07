
import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt

from src.part1.shift import shift_image
from src.part2.features import extract_features
from src.part2.matching import match_descriptors

# load grayscale image
image1 = cv.imread("data/original/part2/wanttobeapilot.png",cv.IMREAD_GRAYSCALE)

# shift image by 30 pixels
image2 = shift_image(image1, 30, 30)

# extract SIFT features
kp1, desc1 = extract_features(image1)
kp2, desc2 = extract_features(image2)

# match descriptors
matches = match_descriptors(desc1, desc2)

# convert our matches to OpenCV DMatch objects
cv_matches = [cv.DMatch(_queryIdx=int(i), _trainIdx=int(j), _distance=float(np.linalg.norm(desc1[i] - desc2[j]))) for i, j in matches]

# Draw first 50 matches
image3 = cv.drawMatches(image1, kp1, image2, kp2, cv_matches[:50], None, flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

# Print information
print("Image 1 keypoints:", len(kp1))
print("Image 2 keypoints:", len(kp2))

print("Image 1 descriptors:", desc1.shape if desc1 is not None else None)
print("Image 2 descriptors:", desc2.shape if desc2 is not None else None)

print("Number of matches:", len(matches))
print("First 50 matches:", matches[:50])

# Visualize
plt.figure(figsize=(16, 8))
plt.imshow(image3, cmap="gray")
plt.title("SIFT Matching - 30 Pixel Shift")
plt.axis("off")
plt.savefig("sift_shift_matches.png", dpi=150, bbox_inches="tight")
plt.close()
