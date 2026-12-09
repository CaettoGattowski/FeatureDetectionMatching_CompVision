import cv2
import matplotlib.pyplot as plt

from src.part3.detector import detect_harris_keypoints

image = cv2.imread("data/hpatches-sequences-release/i_boutique/1.ppm",cv2.IMREAD_GRAYSCALE)

keypoints, response = detect_harris_keypoints(image, max_keypoints=500, threshold=0.01, nms_size=5)

print("Detected keypoints:", len(keypoints))

visualization = cv2.drawKeypoints(image, keypoints, None, color=(0, 255, 0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

plt.figure(figsize=(12, 7))
plt.imshow(visualization, cmap="gray")
plt.title(f"Harris Keypoints: {len(keypoints)}")
plt.axis("off")
plt.tight_layout()
plt.savefig("test_results/qualitative/part3/detector_harris_keypoints_test.png")
