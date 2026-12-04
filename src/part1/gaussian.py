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
    # mode constant = pixels outside the image are assumed to be 0
    # mode reflect = pixels outside the image are reflected
    # cval = 0.0 means that the outer area is considered to have a luminosity of 0.0 (black)
    filtered_image = ndimage.convolve(image, kernel, mode='reflect')
    return filtered_image

def downsample_by_two(image, kernel):
    filtered_image = apply_gaussian_filter(image, kernel)
    # Downsample the image by taking every second pixel in both dimensions
    downsampled_image = filtered_image[::2, ::2]
    return downsampled_image

