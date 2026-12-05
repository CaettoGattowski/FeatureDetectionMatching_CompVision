import numpy as np
from scipy.ndimage import shift

def shift_image(image, x_shift: int, y_shift: int):
    image_shifted = shift(image, shift=[x_shift, y_shift], mode='constant', cval=0)

    return image_shifted