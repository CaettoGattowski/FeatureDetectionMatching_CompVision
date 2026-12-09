import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.part3.harris import compute_harris_response
from src.part3.gradients import compute_gradients

image = cv2.imread("data/hpatches-sequences-release/i_boutique/1.ppm", cv2.IMREAD_GRAYSCALE)

response = compute_harris_response(image, kernel_size=5, sigma=1.0, k=0.04)

Ix, Iy = compute_gradients(image)

print("\nGradient statistics:")
print("Image dtype:", image.dtype)
print("Image range:", image.min(), image.max())

print("Ix dtype:", Ix.dtype)
print("Ix min/max:", Ix.min(), Ix.max())

print("Iy dtype:", Iy.dtype)
print("Iy min/max:", Iy.min(), Iy.max())

print("\nHarris statistics:")
print("Response dtype:", response.dtype)
print("Response min/max:", response.min(), response.max())
print("Positive responses:", np.sum(response > 0))

# keep only positive responses for visualisation
response_positive = np.maximum(response, 0)

# calculate the 99.5th percentile
upper_limit = np.percentile(response_positive, 99.5)

# clip extreme values
response_clipped = np.clip(response_positive, 0, upper_limit)

# normalise to [0,1]
response_normalised = response_clipped / (upper_limit + 1e-12)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(image, cmap="gray")
axes[0].set_title("Original Image")

axes[1].imshow(response_normalised, cmap="hot")
axes[1].set_title("Harris Response")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.savefig("test_results/qualitative/part3/harris_test.png")

print("Harris response statistics:")
print("Minimum:", response.min())
print("Maximum:", response.max())
print("Mean:", response.mean())
print("Positive responses:", np.sum(response > 0))
print("Total pixels:", response.size)
print("99.5 percentile:", np.percentile(response_positive, 99.5))