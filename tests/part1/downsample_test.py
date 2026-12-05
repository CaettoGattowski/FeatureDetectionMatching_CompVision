import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage
from src.part1.gaussian import create_gaussian_kernel, apply_gaussian_filter
from src.part1.downsample import downsample_by_two

# TEST IMAGE
# create an image with alternating black and white pixels
#image = np.zeros((128,128), dtype=np.float32)
#image[:, ::2] = 255 # sets every second column to white (255)
# TEST IMAGE

# REAL IMAGE
# convert the image to grayscale and resize it to a manageable size for testing
image = Image.open("data/original/part1/wanttobeapilot.png").convert("L")
image = np.array(image, dtype=np.float32)

image = np.array(Image.fromarray(image).resize((128, 128)))
# REAL IMAGE

# downsample without gaussian filtering
downsampled_no_filter = image[::2, ::2]

# create gaussian kernel
for sigma in [0.5, 0.8, 1.0, 1.5, 2.0, 8.0]:

    # take different kernel sizes based on sigma to ensure the kernel captures enough of the gaussian distribution
    size = 2 * int(np.ceil(3 * sigma)) + 1
    kernel = create_gaussian_kernel(size=size, sigma=sigma)

    # apply gaussian filtering
    my_filtered_image = apply_gaussian_filter(image, kernel)

    # downsample after gaussian filtering
    downsampled_with_filter = my_filtered_image[::2, ::2]

    # mode constant = pixels outside the image are assumed to be 0
    # mode reflect = pixels outside the image are reflected
    # cval = 0.0 means that the outer area is considered to have a luminosity of 0.0 (black)

    scipy_filtered_image = ndimage.convolve(image, kernel, mode='reflect')
    # visualize results
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))

    axes[0].imshow(image, cmap='gray', vmin=0, vmax=255)
    axes[0].set_title('Original Image')

    axes[1].imshow(downsampled_no_filter, cmap='gray', vmin=0, vmax=255)
    axes[1].set_title('Downsampled without Filter')

    axes[2].imshow(downsampled_with_filter, cmap='gray', vmin=0, vmax=255)
    axes[2].set_title('Downsampled with Gaussian Filter')

    for ax in axes:
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(f"downsampled_wanttobeapilot_sigma_sig{sigma}.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("Maximum difference:",
      np.max(np.abs(my_filtered_image - scipy_filtered_image)))

    print("Results match:",
      np.allclose(my_filtered_image, scipy_filtered_image, atol=1e-5))

    print("Original mean:", image.mean())
    print("Without filter mean:", downsampled_no_filter.mean())
    print("With filter mean:", downsampled_with_filter.mean())

    print("Without filter std:", downsampled_no_filter.std())
    print("With filter std:", downsampled_with_filter.std())

