import numpy as np
from src.part1.gaussian import create_gaussian_kernel, apply_gaussian_filter
from src.part3.gradients import compute_gradients

def compute_harris_response(image, kernel_size=5, sigma=1.0, k=0.04):
    # compute the Harris corner response for a grayscale image
    # kernel_size is the size of the gaussian window
    # sigma is the standard deviation of the gaussian
    # k is the Harris detector parameter

    image = image.astype(np.float32)

    # compute image gradients
    Ix, Iy = compute_gradients(image)

    # compute products of gradients
    Ix2 = Ix**2
    Iy2 = Iy**2
    Ixy = Ix * Iy

    # create gaussian kernel
    kernel = create_gaussian_kernel(kernel_size, sigma)

    # smooth the gradient products
    A = apply_gaussian_filter(Ix2, kernel)
    B = apply_gaussian_filter(Iy2, kernel)
    C = apply_gaussian_filter(Ixy, kernel)

    # compute determinant and trace
    determinant = A * B - C**2
    trace = A + B

    # compute Harris response
    R = determinant - k * (trace ** 2)

    return R