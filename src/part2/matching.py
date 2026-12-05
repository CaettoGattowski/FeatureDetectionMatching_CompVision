import numpy as np

def match_descriptors(desc1, desc2, ratio_threshold=0.75):

    if desc1 is None or desc2 is None:
        return []

    if len(desc1) == 0 or len(desc2) < 2:
        return []

    # calculate euclid distances
    distances = np.linalg.norm(desc1[:, np.newaxis, :] - desc2[np.newaxis, :, :], axis=2)

    # two nearest neighbours for every descriptos of image 1
    nearest_indices = np.argsort(distances, axis=1)[:, :2]

    best_indices = nearest_indices[:, 0]
    best_distances = distances[np.arange(len(desc1)), nearest_indices[:, 0]]
    second_distances = distances[np.arange(len(desc1)), nearest_indices[:, 1]]

    # ratio test
    ratio_mask = best_distances < ratio_threshold * second_distances

    # nearest neighbour from image 2 to image 1
    reverse_best_indices = np.argmin(distances, axis=0)

    # mututal nearest neighbours
    mutual_mask = np.array([reverse_best_indices[best_indices[i]] == i for i in range(len(desc1))])

    # preserve only the matches that pass the checks
    valid_indices = np.where(ratio_mask & mutual_mask)[0]

    matches = [(i, best_indices[i]) for i in valid_indices]

    return matches