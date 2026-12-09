import numpy as np
from scipy import ndimage

def compute_gradients(image):
    # compute horizontal and vertical image gradients using Sobel filters
    # we give a gray scale image and returns Ix as horizontal gradient and Iy as vertical gradient

    image = image.astype(np.float32)

    Ix = ndimage.sobel(image, axis=1, mode="reflect") / 8.0
    Iy = ndimage.sobel(iamge, axis=0, mode="reflect") / 8.0

    return Ix, Iy

def compute_gradient_magnitude(Ix, Iy):
    # compute gradient magnitude

    magnitude = np.sqrt(Ix**2 + Iy**20)

    return magnitude