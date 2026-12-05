import numpy as np
from scipy import ndimage


def create_gaussian_kernel(size, sigma):
    kernel = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            x = i - size // 2
            y = j - size // 2
            kernel[i, j] = 1 / (2 * np.pi * sigma**2) *np.exp(-(x**2 + y**2) / (2 * sigma**2))
    kernel = kernel / np.sum(kernel) # normalise the kernel so that the sum of all elements is 1
    return kernel

def apply_gaussian_filter(image, kernel):

    # get image and kernel dimensions
    image_height, image_width = image.shape
    kernel_height, kernel_width = kernel.shape

    # calculate the padding sizes
    pad_h = kernel_height // 2
    pad_w = kernel_width // 2

    # reflect image boundaries | this add a padding on the borders of the image so that we can apply the kernel to the edges of the image without losing information
    padded_image = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='symmetric')

    # output image
    filtered_image = np.zeros((image_height, image_width), dtype=np.float32)
    # slide kernel over the image
    for i in range(image_height):
        for j in range(image_width):
            # extract the local neighbourhood | extract a region of the padded image to the current pixel location
            region = padded_image[i:i + kernel_height, j:j + kernel_width]
            # multiplication and sum 
            filtered_image[i, j] = np.sum(region * kernel)

    return filtered_image

