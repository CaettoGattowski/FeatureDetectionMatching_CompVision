import cv2
from src.part2.matching import match_descriptors
from src.part2.qualitative import convert_to_cv_matches, save_match_visualization
from src.part3.detector import detect_harris_keypoints
from src.part3.descriptor import compute_patch_descriptors

image1 = cv2.imread("data/hpatches-sequences-release/i_boutique/1.ppm", cv2.IMREAD_GRAYSCALE)

image2 = cv2.imread("data/hpatches-sequences-release/i_boutique/2.ppm", cv2.IMREAD_GRAYSCALE)

# detect harris keypoints
keypoints1, _ = detect_harris_keypoints(image1, max_keypoints=500)
keypoints2, _ = detect_harris_keypoints(image2, max_keypoints=500)

# compute custom descriptors
descriptors1 = compute_patch_descriptors(image1, keypoints1)
descriptors2 = compute_patch_descriptors(image2, keypoints2)

# match descriptors using the part2 matcher
matches = match_descriptors(descriptors1, descriptors2, ratio_threshold=0.25)

print("Image 1 keypoints:", len(keypoints1))
print("Image 2 keypoints:", len(keypoints2))
print("Image 1 descriptors:", descriptors1.shape)
print("Image 2 descriptors:", descriptors2.shape)
print("Number of matches:", len(matches))

example = {
    "scene_name": "i_boutique",
    "scene_type": "illumination",
    "image_index1": 0,
    "image_index2": 1,
    "image1": image1,
    "image2": image2,
    "keypoints1": keypoints1,
    "keypoints2": keypoints2,
    "descriptors1": descriptors1,
    "descriptors2": descriptors2,
    "matches": matches,
    "num_matches": len(matches)
}

save_match_visualization(
    example,
    "test_results/qualitative/part3/custom_harris_patch_matches_test.png",
    "Harris + Custom Patch Descriptor"
)