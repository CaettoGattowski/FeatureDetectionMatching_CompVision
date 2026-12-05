import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from src.part1.upsample import upsample_nearest, upsample_bilinear

image = Image.open("data/original/part1/wanttobeapilot.png").convert("L")

# create a high resolution reference image using lanczos resampling
# It can be used as a low-pass filter or used to smoothly interpolate
# the value of a digital signal between its samples
reference = image.resize((256, 256),Image.Resampling.LANCZOS)
reference = np.array(reference, dtype=np.float32)

# create a low resolution image
low_res = Image.fromarray(reference.astype(np.uint8))
low_res = low_res.resize((128, 128), Image.Resampling.BOX)
low_res = np.array(low_res, dtype=np.float32)

# upsampling using the previous made implementations
nearest = upsample_nearest(low_res)
bilinear = upsample_bilinear(low_res)

# evaluation metrics

def calculate_mse(reference, result):
    return np.mean((reference - result) ** 2)

def calculate_psnr(reference, result, max_pixel_value=255.0):
    mse = calculate_mse(reference, result)

    if mse == 0:
        return float('inf')  # No noise in the signal

    return 10 * np.log10(max_pixel_value ** 2/ mse)

# calculate metrics

mse_nearest = calculate_mse(reference, nearest)
psnr_nearest = calculate_psnr(reference, nearest)

mse_bilinear = calculate_mse(reference, bilinear)
psnr_bilinear = calculate_psnr(reference, bilinear)

# print results
print("Nearest Neighbour")
print("MSE:", mse_nearest)
print("PSNR:", psnr_nearest, "dB")

print("\nBilinear")
print("MSE:", mse_bilinear)
print("PSNR:", psnr_bilinear, "dB")

# display comparison of the images
fig, axes = plt.subplots(1, 4, figsize=(16, 5))

images = [reference, low_res, nearest, bilinear]
titles = ["Reference (256x256)", "Low Resolution (128x128)", "Nearest Neighbour", "Bilinear"]

for ax, img, title in zip(axes, images, titles):
    ax.imshow(img, cmap="gray", interpolation="nearest")
    ax.set_title(title)
    ax.axis("off")

plt.tight_layout()
plt.savefig("upsampling_comparison_metrics.png")