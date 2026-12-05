import numpy as np
from scipy import ndimage
from src.part1.gaussian import create_gaussianpy_kernel, apply_gaussian_filter

kernel = create_gaussian_kernel(size=5, sigma=1.0)
print("Kernel sum:", kernel.sum())
print("Symmetry:", np.allclose(kernel, np.flip(kernel, axis=0)))
print("Symmetry:", np.allclose(kernel, np.flip(kernel, axis=1)))

image = np.full((100, 100), 128, dtype=np.float32) # dummy image with constant value 128
filtered_image = apply_gaussian_filter(image, kernel)

print("Original mean:", image.mean())
print("Filtered mean:", filtered_image.mean())