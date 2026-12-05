import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from src.part1.upsample import upsample_nearest, upsample_bilinear

# TEST IMAGE
# create a test image with alternating black and white pixels
#image = np.zeros((128,128), dtype=np.float32)
#image[:, ::2] = 255 # sets every second column to white (255)
# TEST IMAGE

# REAL IMAGE
# convert the image to grayscale and resize it to a manageable size for testing
image = Image.open("data/original/part1/wanttobeapilot.png").convert("L")
image = np.array(image, dtype=np.float32)

image = np.array(Image.fromarray(image).resize((128, 128)))
# REAL IMAGE

nearest = upsample_nearest(image)
bilinear = upsample_bilinear(image)

print("Original shape:", image.shape)
print("Nearest shape:", nearest.shape)
print("Bilinear shape:", bilinear.shape)

fig, axes = plt.subplots(1, 3, figsize=(15, 6))

axes[0].imshow(image, cmap="gray", interpolation="nearest")
axes[0].set_title("Original")

axes[1].imshow(nearest, cmap="gray", interpolation="nearest")
axes[1].set_title("Nearest Neighbor")

axes[2].imshow(bilinear, cmap="gray", interpolation="nearest")
axes[2].set_title("Bilinear")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

# TEST IMAGE
#plt.savefig("example_upsampling_comparison.png")
# TEST IMAGE

# REAL IMAGE
plt.savefig("upsampled_wanttobeapilot.png")
# REAL IMAGE