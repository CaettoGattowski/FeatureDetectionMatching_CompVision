from src.part2.dataset import load_sequences
from src.part3.custom_retrieval import select_scenes, extract_custom_scene_features, rank_images, evaluate_retrieval
from src.part2.visualisation import plot_resampling_results
from src.part2.qualitative import generate_qualitative_results

sequences = load_sequences()
selected = select_scenes(sequences, seed=32)

all_images = extract_custom_scene_features(selected)

print("Total images:", len(all_images))

for item in all_images[:5]:
    print(item["scene_name"], item["image_index"] + 1, len(item["keypoints"]), item["descriptors"].shape if item["descriptors"] is not None else None)

ranking = rank_images(0, all_images)

print("Query:", all_images[0]["scene_name"])
print("\nTop 10 results:")

for result in ranking[:10]:
    print(result["scene_name"], "Score:", result["score"])

results = evaluate_retrieval(all_images)

print("\nRetrieval evaluation:")
for category, precision in results.items():
    print(f"{category}: {precision:.4f} ({precision * 100:.2f}%)")

# generate baseline retrieval figures
baseline_results = {
    "Baseline": {
        "illumination": results["illumination"],
        "viewpoint": results["viewpoint"],
        "overall": results["overall"],
    }
}

plot_resampling_results(baseline_results, filename_prefix="baseline_custom_harris")
generate_qualitative_results(selected, all_images)