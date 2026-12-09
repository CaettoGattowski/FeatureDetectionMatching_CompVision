import numpy as np
import cv2
from pathlib import Path
from itertools import combinations

from src.part2.matching import match_descriptors


def convert_to_cv_matches(descriptors1, descriptors2, matches):
    # convert the (query_idx, train_idx) pairs to OpenCV DMatch objects
    cv_matches = []

    for query_idx, train_idx in matches:
        distance = cv2.norm( descriptors1[query_idx], descriptors2[train_idx], cv2.NORM_L2)

        cv_matches.append(cv2.DMatch(_queryIdx=int(query_idx), _trainIdx=int(train_idx), _distance=float(distance)))

    return cv_matches


def find_qualitative_examples(selected_scenes, all_images):

    # find the same-scene image pairs with the highest and lowest number of matches

    features = {(item["scene_name"], item["image_index"]): item for item in all_images}

    examples = []

    for scene in selected_scenes:
        # examine every pair of images in the same scene.
        for index1, index2 in combinations(range(len(scene["images"])), 2):

            feature1 = features[(scene["name"], index1)]
            feature2 = features[(scene["name"], index2)]

            descriptors1 = feature1["descriptors"]
            descriptors2 = feature2["descriptors"]

            matches = match_descriptors(descriptors1, descriptors2)

            examples.append({
                "scene_name": scene["name"],
                "scene_type": scene["type"],
                "image_index1": index1,
                "image_index2": index2,
                "image1": scene["images"][index1],
                "image2": scene["images"][index2],
                "keypoints1": feature1["keypoints"],
                "keypoints2": feature2["keypoints"],
                "descriptors1": descriptors1,
                "descriptors2": descriptors2,
                "matches": matches,
                "num_matches": len(matches)
            })

    # sort pairs by number of matches.
    examples.sort(key=lambda x: x["num_matches"])

    failure_example = examples[0]
    success_example = examples[-1]

    return success_example, failure_example


def save_match_visualization(example, output_path, title):
    image1 = example["image1"]
    image2 = example["image2"]

    # convert images to uint8(8bit) for OpenCV visualization
    if image1.dtype != "uint8":
        image1 = np.clip(image1, 0, 255).astype(np.uint8)

    if image2.dtype != "uint8":
        image2 = np.clip(image2, 0, 255).astype(np.uint8)

    # draw and save the matches between two images
    cv_matches = convert_to_cv_matches(
        example["descriptors1"],
        example["descriptors2"],
        example["matches"]
    )

    visualization = cv2.drawMatches(
        image1,
        example["keypoints1"],
        image2,
        example["keypoints2"],
        cv_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(output_path), visualization)

    print(f"\n{title}")
    print(f"Scene: {example['scene_name']}")
    print(f"Change type: {example['scene_type']}")
    print(f"Images: {example['image_index1'] + 1} and" 
          f"{example['image_index2'] + 1}")
    print(f"Number of matches: {example['num_matches']}")
    print(f"Saved to: {output_path}")


def generate_qualitative_results(selected_scenes, all_images):
    success, failure = find_qualitative_examples(selected_scenes, all_images)
    save_match_visualization(success, "test_results/qualitative/origin_success.png", "SUCCESSFUL MATCHING EXAMPLE")

    save_match_visualization(failure,"test_results/qualitative/origin_failure.png", "FAILED MATCHING EXAMPLE")



def generate_resampling_visualization(selected_scenes, original_features, transformed_scenes, transformed_features, output_prefix):
    # visualize matching between original images and transformed images

    features = {(item["scene_name"], item["image_index"]): item for item in original_features}

    transformed = {(item["scene_name"], item["image_index"]): item for item in transformed_features}

    output_dir = Path("test_results/qualitative")

    for scene in selected_scenes:
        # use the first image of the first selected scene
        scene_name = scene["name"]
        image_index = 0

        original = features[(scene_name, image_index)]
        transformed_item = transformed[(scene_name, image_index)]

        matches = match_descriptors(
            original["descriptors"],
            transformed_item["descriptors"]
        )

        example = {
            "scene_name": scene_name,
            "scene_type": scene["type"],
            "image_index1": image_index,
            "image_index2": image_index,
            "image1": scene["images"][image_index],
            "image2": transformed_item_image(
                transformed_scenes, scene_name, image_index
            ),
            "keypoints1": original["keypoints"],
            "keypoints2": transformed_item["keypoints"],
            "descriptors1": original["descriptors"],
            "descriptors2": transformed_item["descriptors"],
            "matches": matches,
            "num_matches": len(matches)
        }

        save_match_visualization(
            example,
            output_dir / f"{output_prefix}.png",
            f"{output_prefix}: {scene_name}, image 1, "
            f"{len(matches)} matches"
        )

        # only one representative pair is needed.
        break


def transformed_item_image(transformed_scenes, scene_name, image_index):
    for scene in transformed_scenes:
        if scene["name"] == scene_name:
            return scene["images"][image_index]

    raise ValueError(f"Scene not found: {scene_name}")
