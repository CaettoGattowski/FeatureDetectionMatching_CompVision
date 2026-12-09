import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def plot_resampling_results(results, filename_prefix):
    # create comparison figures for resampling experiments
    # the results is a dictionary with experiments and their evaluation results
    
    output_dir = Path("test_results/metrics/part2")
    output_dir.mkdir(parents=True, exist_ok=True)

    experiments = list(results.keys())

    illumination = [results[name]["illumination"] * 100 for name in experiments]

    viewpoint = [results[name]["viewpoint"] * 100 for name in experiments]

    overall = [results[name]["overall"] * 100 for name in experiments]

    average_matches = [results[name].get("average_matches") for name in experiments]

    # figure 1: overall precision@5
    plt.figure(figsize=(8, 5))
    bars = plt.bar(experiments, overall)

    plt.ylabel("Precision@5 (%)")
    plt.title("Overall Retrieval Performance")
    plt.ylim(0, 100)

    for bar, value in zip(bars, overall):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{value: .2f}%", ha="center")

        plt.tight_layout()
        plt.savefig(output_dir / f"{filename_prefix}_overall.png", dpi=200)
        plt.close()

    # figure 2: Illumination & viewpoint
    x = np.arange(len(experiments))
    width = 0.35

    plt.figure(figsize=(9, 5))
    
    bars1 = plt.bar(x - width / 2, illumination, width, label="Illumination")
    bars2 = plt.bar(x + width / 2, viewpoint, width, label="Viewpoint")

    plt.xticks(x, experiments)
    plt.ylabel("Precision@5 (%)")
    plt.title("Retrieval Performance by Scene Type")
    plt.ylim(0, 100)
    plt.legend()

    for bars in [bars1, bars2]:
        for bar in bars:
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{bar.get_height():.2f}", ha="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_dir / f"{filename_prefix}_scene_types.png", dpi=200)
    plt.close()

    # Figure 3: Average number of matches
    valid_results = [
        (name, value)
        for name, value in zip(experiments, average_matches)
        if value is not None
    ]

    if valid_results:
        match_names, match_values = zip(*valid_results)

        plt.figure(figsize=(8, 5))
        bars = plt.bar(match_names, match_values)

        plt.ylabel("Average number of matches")
        plt.title("Average Number of Matches")

        for bar, value in zip(bars, match_values):
            plt.text( bar.get_x() + bar.get_width() / 2,bar.get_height() + 2, f"{value:.2f}", ha="center")

        plt.tight_layout()
        plt.savefig(output_dir / f"{filename_prefix}_matches.png", dpi=200)
        plt.close()

    print(f"\nFigures saved in: {output_dir}")
