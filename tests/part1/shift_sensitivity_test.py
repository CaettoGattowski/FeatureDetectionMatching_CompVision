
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

# downsample without Gaussian filtering pre shift
downsampled_no_filter_pre_shift = image[::2, ::2]

# downsample without Gaussian filtering post shift
downsampled_no_filter_post_shift = image_shifted[::2, ::2]

# create Gaussian kernel    
size = 5
sigma = 1.0
kernel = create_gaussian_kernel(size, sigma)

# apply Gaussian filtering on pre shifted image
filtered_image_pre_shift = apply_gaussian_filter(image, kernel)

# apply Gaussian filtering on post shift
filtered_image_post_shift = apply_gaussian_filter(image_shifted, kernel)

# downsample after Gaussian filtering on pre shift image
downsampled_with_filter_pre_shift = filtered_image_pre_shift[::2, ::2]

# downsample after Gaussian filtering on post shift image
downsampled_with_filter_post_shift = filtered_image_post_shift[::2, ::2]

# shift after downsampling and applying filter 
shifted_downsampled_with_filter = shift_image(downsampled_with_filter_pre_shift, 1, 1)


# Visualization
fig, axes = plt.subplots(1, 7, figsize=(28, 6))

fig, axes = plt.subplots(3, 3, figsize=(15, 12))

images = [
    image,
    downsampled_no_filter_pre_shift,
    downsampled_with_filter_pre_shift,
    shifted_downsampled_with_filter,
    image_shifted,
    downsampled_no_filter_post_shift,
    downsampled_with_filter_post_shift
]

titles = [
    "Original",
    "Downsampled - No Filter",
    "Downsampled - Gaussian",
    "Downsampled then Shifted",
    "Original Shifted",
    "Shifted then Downsampled - No Filter",
    "Shifted then Downsampled - Gaussian"
]

# Flatten the 3x3 axes array to iterate easily
axes = axes.flatten()

for ax, img, title in zip(axes, images, titles):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=10)
    ax.axis("off")

# Hide the two unused subplots
for ax in axes[len(images):]:
    ax.axis("off")

plt.tight_layout()
plt.savefig(
    "downsampled_wanttobeapilot_shifted.png",
    dpi=150,
    bbox_inches="tight"
)
plt.close()