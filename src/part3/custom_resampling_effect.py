from src.part1.downsample import downsample_by_two
from src.part1.gaussian import create_gaussian_kernel, apply_gaussian_filter
from src.part1.upsample import upsample_nearest, upsample_bilinear
from src.part1.shift import shift_image
from src.part3.custom_features import extract_custom_features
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


def extract_transformed_features(transformed_scenes, max_keypoints=500, patch_size=7):
    all_images = []

    for scene in transformed_scenes:
        for image_index, image in enumerate(scene["images"]):

            keypoints, descriptors = extract_custom_features(image, max_keypoints=max_keypoints, patch_size=patch_size)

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

    # every original image is used as a query
    for query in original_features:

        scores = []

        # compare the query against all transformed images
        for candidate in transformed_features:

            matches = match_descriptors(
                query["descriptors"],
                candidate["descriptors"]
            )

            # check if this candidate is the transformed version
            # of the query image itself
            same_image = (
                query["scene_name"] == candidate["scene_name"]
                and query["image_index"] == candidate["image_index"]
            )

            if same_image:
                paired_matches.append(len(matches))
                continue

            # Store the similarity score for retrieval
            scores.append({
                "scene_name": candidate["scene_name"],
                "image_index": candidate["image_index"],
                "score": len(matches)
            })

        # rank candidates by number of matches
        scores.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        # select the top-n results
        top_results = scores[:top_n]

        # count relevant images (same scene as query)
        relevant_count = sum(
            result["scene_name"] == query["scene_name"]
            for result in top_results
        )

        # calculate Precision@5
        precision = relevant_count / top_n

        precisions[query["scene_type"]].append(precision)

    # calculate average precision for each category
    results = {}

    for category, values in precisions.items():
        results[category] = (
            sum(values) / len(values) if values else 0.0
        )

    # calculate overall Precision@5
    all_precisions = (
        precisions["illumination"] + precisions["viewpoint"]
    )

    results["overall"] = (
        sum(all_precisions) / len(all_precisions)
        if all_precisions else 0.0
    )

    # average matches between each original image
    # and its own transformed version
    results["average_matches"] = (
        sum(paired_matches) / len(paired_matches)
        if paired_matches else 0.0
    )

    return results
