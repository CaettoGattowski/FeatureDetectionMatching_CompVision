import cv2
import matplotlib.pyplot as plt

from src.part2.features import extract_features
from src.part2.matching import match_descriptors

# load two grayscale images
image1 = cv2.imread("data/original/part2/clankerslop.jpg", cv2.IMREAD_GRAYSCALE)
image2 = cv2.imread("data/original/part2/wanttobeapilot.png", cv2.IMREAD_GRAYSCALE)

# extract features

kp1, desc1 = extract_features(image1)
kp2, desc2 = extract_features(image2)

matches = match_descriptors(desc1, desc2)

# print information
print("Image 1 keypoints:", len(kp1))
print("Image 2 keypoints:", len(kp2))

print("Image 1 descriptors:", desc1.shape if desc1 is not None else None)
print("Image 2 descriptors:", desc2.shape if desc2 is not None else None)

print("Number of matches:", len(matches))
print("First 10 matches:", matches[:10])