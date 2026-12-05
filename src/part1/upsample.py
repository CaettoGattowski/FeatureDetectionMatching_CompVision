import numpy as np

def upsample_nearest(image):

    height, width = image.shape

    output = np.zeros((height * 2, width * 2), dtype=image.dtype)

    for i in range(height):
        for j in range(width):
            output[2 * i, 2* j] = image[i, j]
            output[2 * i, 2 * j + 1] = image[i, j]
            output[2 * i + 1, 2 * j] = image[i, j]
            output[2 * i + 1, 2 * j + 1] = image[i, j]
    return output

def upsample_bilinear(image):

    height, width = image.shape

    new_height = height * 2
    new_width = width * 2

    output = np.zeros((new_height, new_width), dtype=np.float32)

    for i in range(new_height):
        for j in range(new_width):

            # map output coordinates to input coordinates
            y = (i + 0.5) / 2.0 - 0.5
            x = (j + 0.5) / 2.0 - 0.5

            y = np.clip(y, 0, height - 1)
            x = np.clip(x, 0, width - 1)
            
            y0 = int(np.floor(y))
            x0 = int(np.floor(x))

            y1 = min(y0 + 1, height - 1)
            x1 = min(x0 + 1, width - 1)

            # distances for interpolation
            a = x - x0
            b = y - y0

            # four neighbouring pixels
            Q11 = image[y0, x0]
            Q12 = image[y0, x1]
            Q21 = image[y1, x0]
            Q22 = image[y1, x1]

            # bilinear interpolation 
            output[i, j] = ((1 - a) * (1 - b) * Q11 + a * (1 - b) * Q21 + (1 - a) * b * Q12 + a * b * Q22)

    return output
    