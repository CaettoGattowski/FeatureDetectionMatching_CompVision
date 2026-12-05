import numpy as np
from src.part1.gaussian import apply_gaussian_filter

def downsample_by_two(image, kernel):
    filtered_image = apply_gaussian_filter(image, kernel)
    # Downsample the image by taking every second pixel in both dimensions
    downsampled_image = filtered_image[::2, ::2]
    return downsampled_image