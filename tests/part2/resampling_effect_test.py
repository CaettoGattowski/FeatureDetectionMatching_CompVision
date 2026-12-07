
from src.part2.dataset import load_sequences
from src.part2.retrieval import select_scenes
from src.part2.resampling_effect import transform_sequences, extract_transformed_features, evaluate_cross_retrieval


# Load dataset and select the same 30 scenes
sequences = load_sequences()
selected = select_scenes(sequences)

print("Selected scenes:", len(selected))


# extract original features
from src.part2.retrieval import extract_scene_features

original_features = extract_scene_features(selected)

print("Original images:", len(original_features))


# downsampling without Gaussian filter
print("\nPreparing downsampling WITHOUT Gaussian filter...")

down_no_filter = transform_sequences(selected,use_filter=False)

features_no_filter = extract_transformed_features(down_no_filter)

results_no_filter = evaluate_cross_retrieval(original_features, features_no_filter)


# gaussian filter + downsampling
print("\nPreparing downsampling WITH Gaussian filter...")

down_with_filter = transform_sequences(selected,use_filter=True)

features_with_filter = extract_transformed_features(down_with_filter)

results_with_filter = evaluate_cross_retrieval(original_features, features_with_filter)


# print results
print("\n===== WITHOUT GAUSSIAN FILTER =====")

for category, value in results_no_filter.items():
    if category == "average_matches":
        print(f"{category}: {value:.2f}")
    else:
        print(f"{category}: {value:.4f} ({value * 100:.2f}%)")


print("\n===== WITH GAUSSIAN FILTER =====")

for category, value in results_with_filter.items():
    if category == "average_matches":
        print(f"{category}: {value:.2f}")
    else:
        print(f"{category}: {value:.4f} ({value * 100:.2f}%)")
