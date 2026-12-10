import numpy as np

def compute_patch_descriptors(image, keypoints, patch_size=5):
    # compute normalised image-patch descriptors around keypoints
    # image is the grayscale image
    # keypoints is the list of OpenCV kepoints selected by the detector of harris response
    # patch_size is the size of the square image patch (must be odd)
    # we get descriptors that are a numpPy array with shape (number_of_keypoints, patch_size * patch_size)

    if patch_size <= 0 or patch_size % 2 == 0:
        raise ValueError("patch_size must be a positive odd number")

    image = image.astype(np.float32)

    half_size = patch_size // 2

    # pad the image to handle keypoints near the borders
    padded_image = np.pad(image, ((half_size, half_size), (half_size, half_size)), mode="reflect")

    descriptors = []

    for keypoint in keypoints:

        # get keypoint coordinates
        x, y = keypoint.pt
        x = int(round(x))
        y = int(round(y))

        # extract patch around keypoint
        patch = padded_image[y:y + patch_size, x:x + patch_size]

        # convert patch into a 1D vector
        descriptor = patch.flatten()

        # normalise descriptor
        mean = np.mean(descriptor)
        std = np.std(descriptor)

        if std > 1e-8:
            descriptor = (descriptor - mean) / std
        else:
            descriptor = np.zeros_like(descriptor)

        descriptors.append(descriptor)

    if len(descriptors) == 0:
        return np.empty((0, patch_size * patch_size), dtype=np.float32)

    return np.asarray(descriptors, dtype=np.float32)