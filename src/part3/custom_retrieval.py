import cv2
import random
from src.part3.custom_features import extract_custom_features
from src.part2.matching import match_descriptors


def select_scenes(sequences, per_category=15, seed=32):
    rng = random.Random(seed)

    illumination = [s for s in sequences if s["type"] == "illumination"]

    viewpoint = [s for s in sequences if s["type"] == "viewpoint"]

    selected_illumination = rng.sample(illumination, per_category)

    selected_viewpoint = rng.sample(viewpoint, per_category)

    return selected_illumination + selected_viewpoint

# every images requires feature extraction only once. After retrieval, we can compare the already existing calculated descriptors
def extract_custom_scene_features(selected_scenes, max_keypoints=500, patch_size=7):
    all_images = []

    # pass through every selected scene
    for scene in selected_scenes:
        # pass from the 6 images of the scene
        for image_index, image in enumerate(scene["images"]):
            # applies SIFT and returns keypoints and descriptors
            keypoints, descriptors = extract_custom_features(image, max_keypoints=max_keypoints, patch_size=patch_size)
            # saves the characteristics and the ID of the image and the scene
            all_images.append({
                "scene_name": scene["name"],
                "scene_type": scene["type"],
                "image_index": image_index,
                "keypoints": keypoints,
                "descriptors": descriptors
            })
    # return the characteristics of the 180 images
    return all_images

def rank_images(query_index, all_images):
    # query is the image we use for searching
    query = all_images[query_index]
    query_descriptors = query["descriptors"]

    scores = []
    
    # candidate is every other image we compare to query
    for candidate_index, candidate in enumerate(all_images):
        
        if candidate_index == query_index:
            continue

        candidate_descriptors = candidate["descriptors"]

        matches = match_descriptors(query_descriptors, candidate_descriptors)

        # similarity score is the number of correspondances the matcher finds
        scores.append({
            "image_index": candidate_index,
            "scene_name": candidate["scene_name"],
            "scene_type": candidate["scene_type"],
            "score": len(matches)
        })

    # ranking by sorting from highest to lowest matches
    scores.sort(key=lambda item: item["score"], reverse=True)

    return scores


def evaluate_retrieval(all_images, top_n=5):
    precisions = {
        "illumination": [],
        "viewpoint": []
    }
    # relevant image is an image that belongs in the same scene with the query
    for query_index, query in enumerate(all_images):
        ranking = rank_images(query_index, all_images)
        
        # top-5 the 5 images with the highest similarity score
        top_results = ranking[:top_n]

        relevant_count = sum(result["scene_name"] == query["scene_name"] for result in top_results)
        # precision@5 the percentage of the 5 first results that are relevant
        # average precision@5 of all the queries of the category
        precision = relevant_count / top_n

        precisions[query["scene_type"]].append(precision)

    results = {}

    for scene_type, values in precisions.items():
        results[scene_type] = sum(values) / len(values)

    results["overall"] = (sum(precisions["illumination"] + precisions["viewpoint"]) / len(all_images))

    return results
