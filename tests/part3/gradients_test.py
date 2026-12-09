import cv2
import matplotlib.pyplot as plt

from src.part3.gradients import (
    compute_gradients,
    compute_gradient_magnitude
)

image = cv2.imread("data/hpatches-sequences-release/i_boutique/1.ppm", cv2.IMREAD_GRAYSCALE)

Ix, Iy = compute_gradients(image)
magnitude = compute_gradient_magnitude(Ix, Iy)

fig, axes = plt.subplots(1, 4, figsize=(16, 5))

axes[0].imshow(image, cmap="gray")
axes[0].set_title("Original")

axes[1].imshow(Ix, cmap="gray")
axes[1].set_title("Gradient X")

axes[2].imshow(Iy, cmap="gray")
axes[2].set_title("Gradient Y")

axes[3].imshow(magnitude, cmap="gray")
axes[3].set_title("Gradient Magnitude")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.savefig("test_results/qualitative/part3/gradients_test.png")
