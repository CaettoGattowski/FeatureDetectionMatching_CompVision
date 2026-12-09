
from src.part2.dataset import load_sequences
from src.part2.retrieval import select_scenes
from src.part2.resampling_effect import transform_sequences, extract_transformed_features, evaluate_cross_retrieval
from src.part2.visualisation import plot_resampling_results
from src.part2.qualitative import generate_resampling_visualization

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

down_no_filter = transform_sequences(selected, downsample=True, use_filter=False, use_nearest=False, use_bilinear=False, use_shift=False)

features_no_filter = extract_transformed_features(down_no_filter)

results_no_filter = evaluate_cross_retrieval(original_features, features_no_filter)


# downsampling with gaussian filter
print("\nPreparing downsampling WITH Gaussian filter...")

down_with_filter = transform_sequences(selected, downsample=True, use_filter=True, use_nearest=False, use_bilinear=False, use_shift=False)

features_with_filter = extract_transformed_features(down_with_filter)

results_with_filter = evaluate_cross_retrieval(original_features, features_with_filter)

# upsampling with nearest neighbour
print("\nPreparing upsampling WITH Nearest Neighbour...")
up_nearest = transform_sequences(selected, downsample=False, use_filter=False, use_nearest=True, use_bilinear=False, use_shift=False)

features_up_nearest = extract_transformed_features(up_nearest)

results_up_nearest = evaluate_cross_retrieval(original_features, features_up_nearest)

# upsampling with bilinear interpolation
print("\nPreparing upsampling WITH Bilinear Interpolation...")
up_bilinear = transform_sequences(selected, downsample=False, use_filter=False, use_nearest=False, use_bilinear=True, use_shift=False)

features_up_bilinear = extract_transformed_features(up_bilinear)

results_up_bilinear = evaluate_cross_retrieval(original_features, features_up_bilinear)

# shifting by one pixel
print("\nPreparing shifting by one pixel...")
shift_by_one = transform_sequences(selected, downsample=False, use_filter=False, use_nearest=False, use_bilinear=False, use_shift=True)

features_shift_by_one = extract_transformed_features(shift_by_one)

results_shift_by_one = evaluate_cross_retrieval(original_features, features_shift_by_one)

# print results
print("\n===== DOWNSAMPING WITHOUT GAUSSIAN FILTER =====")

for category, value in results_no_filter.items():
    if category == "average_matches":
        print(f"{category}: {value:.2f}")
    else:
        print(f"{category}: {value:.4f} ({value * 100:.2f}%)")


print("\n===== DOWNSAMPLING WITH GAUSSIAN FILTER =====")

for category, value in results_with_filter.items():
    if category == "average_matches":
        print(f"{category}: {value:.2f}")
    else:
        print(f"{category}: {value:.4f} ({value * 100:.2f}%)")

print("\n===== UPSAMPLING WITH NEAREST NEIGHBOUR =====")

for category, value in results_up_nearest.items():
    if category == "average_matches":
        print(f"{category}: {value:.2f}")
    else:
        print(f"{category}: {value:.4f} ({value * 100:.2f}%)")

print("\n===== UPSAMPLING WITH BILINEAR INTERPOLATION =====")

for category, value in results_up_bilinear.items():
    if category == "average_matches":
        print(f"{category}: {value:.2f}")
    else:
        print(f"{category}: {value:.4f} ({value * 100:.2f}%)")

print("\n===== SHIFTING BY ONE PIXEL =====")

for category, value in results_shift_by_one.items():
    if category == "average_matches":
        print(f"{category}: {value:.2f}")
    else:
        print(f"{category}: {value:.4f} ({value * 100:.2f}%)")

# generate figure metrics for downsampling
plot_resampling_results(
    {
        "No Gaussian": results_no_filter,
        "Gaussian": results_with_filter
    },
    filename_prefix="downsampling"
)

# generate figure metrics for upsampling
plot_resampling_results(
    {
        "Nearest Neighbor": results_up_nearest,
        "Bilinear": results_up_bilinear
    },
    filename_prefix="upsampling"
)

# generate figure metrics for shifting by one pixel
plot_resampling_results(
    {
        "Shift Pixels by one": results_shift_by_one
    },
    filename_prefix="shifting_by_one"
)

# generate qualitative test for downsampling without filter
generate_resampling_visualization(
    selected,
    original_features,
    down_no_filter,
    features_no_filter,
    "downsampling_no_filter"
)

# generate qualitative test for downsampling with filter
generate_resampling_visualization(
    selected,
    original_features,
    down_with_filter,
    features_with_filter,
    "downsampling_gaussian"
)

# generate qualitative test for upsaming with neareast neighbour
generate_resampling_visualization(
    selected,
    original_features,
    up_nearest,
    features_up_nearest,
    "upsampling_nearest"
)

# generate qualitative test for upsampling with bilinear
generate_resampling_visualization(
    selected,
    original_features,
    up_bilinear,
    features_up_bilinear,
    "upsampling_bilinear"
)

# generate qualitative test for shifting by one pixel
generate_resampling_visualization(
    selected,
    original_features,
    shift_by_one,
    features_shift_by_one,
    "shift_by_one"
)