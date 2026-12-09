
from src.part1.downsample import downsample_by_two
from src.part1.gaussian import create_gaussian_kernel, apply_gaussian_filter
from src.part1.upsample import upsample_nearest, upsample_bilinear
from src.part1.shift import shift_image
from src.part2.features import extract_features
from src.part2.matching import match_descriptors


def transform_sequences(selected_scenes, downsample=False, use_filter=False, use_nearest=False, use_bilinear=False, use_shift=False):
    transformed_scenes = []

    kernel = create_gaussian_kernel(5, 1.0)
    x_shift = 1
    y_shift = 1

    for scene in selected_scenes:
        transformed_images = []

        for image in scene["images"]:

            #downsample check
            if downsample:
                if use_filter:
                    transformed_image = downsample_by_two(image, kernel)
                else:
                    transformed_image = image[::2, ::2]
            
            # upsample check
            elif use_nearest:
                transformed_image = upsample_nearest(image)

            elif use_bilinear:
                transformed_image = upsample_bilinear(image)
            
            # shift check
            elif use_shift:
                transformed_image = shift_image(image, x_shift, y_shift)


            transformed_images.append(transformed_image)

        transformed_scenes.append({
            "name": scene["name"],
            "type": scene["type"],
            "images": transformed_images
        })

    return transformed_scenes


def extract_transformed_features(transformed_scenes):
    all_images = []

    for scene in transformed_scenes:
        for image_index, image in enumerate(scene["images"]):

            keypoints, descriptors = extract_features(image)

            all_images.append({
                "scene_name": scene["name"],
                "scene_type": scene["type"],
                "image_index": image_index,
                "keypoints": keypoints,
                "descriptors": descriptors
            })

    return all_images


def evaluate_cross_retrieval(original_features, transformed_features, top_n=5):

    precisions = {
        "illumination": [],
        "viewpoint": []
    }

    paired_matches = []

    for query_index, query in enumerate(original_features):

        scores = []

        for candidate_index, candidate in enumerate(transformed_features):

            matches = match_descriptors(
                query["descriptors"],
                candidate["descriptors"]
            )

            # Matching original image with its own transformed version
            if (
                query["scene_name"] == candidate["scene_name"]
                and query["image_index"] == candidate["image_index"]
            ):
                paired_matches.append(len(matches))

            scores.append({
                "scene_name": candidate["scene_name"],
                "image_index": candidate["image_index"],
                "score": len(matches)
            })

        # Rank candidates by number of matches
        scores.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        top_results = scores[:top_n]

        # Count relevant images: same scene, excluding the same image
        relevant_count = sum(
            result["scene_name"] == query["scene_name"]
            and result["image_index"] != query["image_index"]
            for result in top_results
        )

        precision = relevant_count / top_n

        precisions[query["scene_type"]].append(precision)

    results = {}

    for category, values in precisions.items():
        results[category] = sum(values) / len(values)

    all_precisions = (
        precisions["illumination"] + precisions["viewpoint"]
    )

    results["overall"] = sum(all_precisions) / len(all_precisions)

    results["average_matches"] = (
        sum(paired_matches) / len(paired_matches)
    )

    return results
