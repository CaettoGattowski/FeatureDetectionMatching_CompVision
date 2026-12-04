import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from src.part1.gaussian import create_gaussian_kernel, apply_gaussian_filter, downsample_by_two

# create an image with alternating black and white pixels
image = np.zeros((128,128), dtype=np.float32)
image[:, ::2] = 255 # sets every second column to white (255)

# downsample without gaussian filtering
downsampled_no_filter = image[::2, ::2]

# create gaussian kernel
kernel = create_gaussian_kernel(size=5, sigma=1.0)

# apply gaussian filtering
filtered_image = apply_gaussian_filter(image, kernel)

# downsample after gaussian filtering
downsampled_with_filter = filtered_image[::2, ::2]

# visualize results
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(image, cmap='gray', vmin=0, vmax=255)
axes[0].set_title('Original Image')

axes[1].imshow(downsampled_no_filter, cmap='gray', vmin=0, vmax=255)
axes[1].set_title('Downsampled without Filter')

axes[2].imshow(downsampled_with_filter, cmap='gray', vmin=0, vmax=255)
axes[2].set_title('Downsampled with Gaussian Filter')

for ax in axes:
    ax.axis('off')

plt.tight_layout()
plt.savefig("example_downsampling_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

print("Original mean:", image.mean())
print("Without filter mean:", downsampled_no_filter.mean())
print("With filter mean:", downsampled_with_filter.mean())

print("Without filter std:", downsampled_no_filter.std())
print("With filter std:", downsampled_with_filter.std())