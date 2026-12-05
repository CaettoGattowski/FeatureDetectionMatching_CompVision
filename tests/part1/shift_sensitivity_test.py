
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from src.part1.gaussian import create_gaussian_kernel, apply_gaussian_filter
from src.part1.shift import shift_image

# load image
image = Image.open("data/original/part1/wanttobeapilot.png").convert("L")

image = np.array(image, dtype=np.float32)
image = np.array(Image.fromarray(image).resize((128, 128)))

# shift image by one pixel in x and y
image_shifted = shift_image(image, 1, 1)

# downsample without Gaussian filtering
downsampled_no_filter_shifted = image_shifted[::2, ::2]

# create Gaussian kernel
size = 5
sigma = 1.0
kernel = create_gaussian_kernel(size, sigma)

# apply Gaussian filtering
filtered_image_shifted = apply_gaussian_filter(image_shifted, kernel)

# Downsample after Gaussian filtering
downsampled_with_filter_shifted = filtered_image_shifted[::2, ::2]

# Visualization
fig, axes = plt.subplots(1, 3, figsize=(15, 6))

axes[0].imshow(image_shifted, cmap='gray', vmin=0, vmax=255)
axes[0].set_title('Shifted Original')

axes[1].imshow(downsampled_no_filter_shifted, cmap='gray', vmin=0, vmax=255)
axes[1].set_title('Downsampled without Filter')

axes[2].imshow(downsampled_with_filter_shifted, cmap='gray', vmin=0, vmax=255)
axes[2].set_title('Downsampled with Gaussian Filter')

for ax in axes:
    ax.axis('off')

plt.tight_layout()
plt.savefig("downsampled_wanttobeapilot_shifted.png", dpi=150, bbox_inches="tight")
plt.close()
