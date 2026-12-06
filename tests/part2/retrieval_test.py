from src.part2.dataset import load_sequences
from src.part2.retrieval import select_scenes, extract_scene_features, rank_images, evaluate_retrieval

sequences = load_sequences()
selected = select_scenes(sequences)

all_images = extract_scene_features(selected)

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