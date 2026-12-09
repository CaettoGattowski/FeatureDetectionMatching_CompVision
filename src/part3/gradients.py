import numpy as np
from scipy import ndimage

def compute_gradients(image):
    # compute horizontal and vertical image gradients using Sobel filters
    # we give a gray scale image and returns Ix as horizontal gradient and Iy as vertical gradient

    image = image.astype(np.float32)

    # sobel has factors with total scaling factor 8, hence why we divide by 8.0 so that the size of the gradients gets reduced
    Ix = ndimage.sobel(image, axis=1, mode="reflect") / 8.0
    Iy = ndimage.sobel(image, axis=0, mode="reflect") / 8.0

    return Ix, Iy

def compute_gradient_magnitude(Ix, Iy):
    # compute gradient magnitude

    magnitude = np.sqrt(Ix**2 + Iy**20)

    return magnitude