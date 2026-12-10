# FeatureDetectionMatching_CompVision

## Overview

SOS THIS PROJECT serves as the first assignment(soon to add the 2nd assignment inside as well) for the class of Advanced Computer Vision which is in my first semester of the master's degree with title: Digital Media and Computational Intelligence.

This project implements and evaluates image feature detection and matching techniques under different image transformations.

The project is divided into three main parts:

- **Part 1 – Image Resampling:** Implementation of Gaussian filtering, image downsampling, upsampling, and image translation.
- **Part 2 – Baseline Matching Pipeline:** Feature detection and description using SIFT, a custom descriptor matching algorithm, and image retrieval evaluation.
- **Part 3 – Custom Feature Detection and Description:** Implementation of a Harris corner detector and a normalized patch descriptor, followed by evaluation and comparison with the SIFT baseline.

The experiments use the HPatches dataset to evaluate the robustness of feature matching under illumination changes, viewpoint changes, and image resampling operations.

## Requirements

The project uses Python and the following libraries:

- NumPy
- SciPy
- OpenCV (opencv-contrib-python)
- Matplotlib
- Pandas
- scikit-image
- Jupyter
- ipykernel
- pytest

## Dataset

The experiments use the **HPatches dataset**, which contains image sequences of different scenes under illumination and viewpoint changes.

Each sequence contains six images of the same scene:

- `i_*`: Illumination changes.
- `v_*`: Viewpoint changes.

The experiments use a fixed subset of 30 scenes:

- 15 illumination sequences.
- 15 viewpoint sequences.

The selected scenes are determined using a fixed random seed to ensure reproducibility.

The dataset is not included in the repository.

# Dataset Setup

This project uses the HPatches dataset.

1. Download the hpatches dataset from hugging face

2. Extract the dataset into:

   data/hpatches-sequences-release/

3. Run the evaluation scripts from the project root.

## Part 1 – Image Resampling

The first part implements basic image processing operations from scratch.

### Implemented operations

**Gaussian filtering**
- Construction of a 2D Gaussian kernel.
- Kernel normalization.
- Manual convolution with an image.

**Downsampling**
- Reduction of image resolution by a factor of two.
- Comparison between downsampling with and without Gaussian pre-filtering.

**Upsampling**
- Nearest-neighbor interpolation.
- Bilinear interpolation.

**Image translation**
- Translation of an image by specified horizontal and vertical offsets.

The purpose of this part is to investigate how resampling operations affect image information and local image structures.

## Part 2 – Baseline Matching Pipeline

The second part implements a classical feature matching and image retrieval pipeline.

### Feature detection and description

SIFT is used through OpenCV to detect keypoints and compute feature descriptors.

The maximum number of requested keypoints per image is 500.

### Descriptor matching

The descriptor matching algorithm is implemented manually using:

1. Euclidean distance in descriptor space.
2. The nearest-neighbor ratio test.
3. Mutual nearest-neighbor consistency.

A match is accepted only when it satisfies both the ratio test and the mutual nearest-neighbor condition.

### Image retrieval

Each image is used as a query against the remaining images in the selected dataset.

The similarity between two images is defined as the number of accepted feature matches.

Images are ranked according to their matching scores.

The evaluation metric is **Precision@5**, since each query has five relevant images belonging to the same scene.

Results are reported separately for illumination and viewpoint sequences, as well as overall.

### SIFT baseline results

| Category | Precision@5 |
|---|---:|
| Illumination | 94.44% |
| Viewpoint | 88.67% |
| **Overall** | **91.56%** |

## Part 3 – Custom Harris-Based Method

The third part implements a custom feature detection and description method.

### Harris corner detector

The detector is implemented from scratch and consists of:

1. Computation of image gradients using Sobel filters.
2. Computation of the gradient products.
3. Gaussian smoothing of the gradient products.
4. Computation of the Harris response.
5. Thresholding and non-maximum suppression.
6. Selection of the strongest keypoints.

The detector uses a maximum of 500 keypoints per image.

### Custom patch descriptor

A normalized patch descriptor is implemented around each detected keypoint.

The descriptor:
- Extracts a local image patch.
- Flattens the patch into a one-dimensional vector.
- Normalizes the vector using its mean and standard deviation.

A patch size of 7 × 7 pixels is used in the reported custom retrieval experiments, producing descriptors of 49 dimensions.

The same descriptor matching algorithm from Part 2 is reused to evaluate the custom features.

### Custom baseline results

| Category | Precision@5 |
|---|---:|
| Illumination | 93.78% |
| Viewpoint | 60.44% |
| **Overall** | **77.11%** |

## Resampling Experiments

The custom Harris-based method is also evaluated under five image transformations.

The original images are used as queries, while their transformed versions form the candidate database. The transformed version of the query itself is excluded from the retrieval ranking, but its match count is recorded separately.

| Experiment | Illumination | Viewpoint | Overall | Average Matches |
|---|---:|---:|---:|---:|
| Downsampling without Gaussian | 32.89% | 33.11% | 33.00% | 19.82 |
| Downsampling with Gaussian | 35.56% | 42.44% | 39.00% | 24.71 |
| Upsampling – Nearest Neighbor | 9.78% | 5.33% | 7.56% | 4.42 |
| Upsampling – Bilinear | 3.56% | 2.44% | 3.00% | 0.86 |
| Shift by one pixel | 91.33% | 51.56% | 71.44% | 372.30 |

### Observations

- Gaussian pre-filtering improves retrieval performance during downsampling by reducing aliasing.
- Upsampling significantly reduces matching performance, particularly with bilinear interpolation.
- The custom method is relatively robust to a one-pixel translation.
- Viewpoint changes remain more challenging than illumination changes.

## Overall Comparison

The two feature extraction methods are compared using the same HPatches subset and retrieval evaluation protocol.

| Method | Illumination | Viewpoint | Overall |
|---|---:|---:|---:|
| SIFT | 94.44% | 88.67% | **91.56%** |
| Harris + Patch Descriptor | 93.78% | 60.44% | **77.11%** |

### Conclusions

SIFT achieves the best overall retrieval performance, particularly under viewpoint variations.

The custom Harris-based method achieves comparable performance to SIFT under illumination changes, demonstrating that a relatively simple detector and normalized patch descriptor can provide effective results in certain conditions.

However, the custom method is more sensitive to viewpoint changes and image resampling operations. Its performance decreases significantly under upsampling, while Gaussian pre-filtering provides a moderate improvement during downsampling.

Overall, the experiments demonstrate the importance of feature descriptor design and invariance properties for reliable image matching.

## Results and Visualizations

Quantitative plots and qualitative matching examples are saved in the results directories.

- `test_results/metrics/`: Quantitative evaluation plots.
- `test_results/qualitative/`: Feature matching visualizations.

The qualitative examples illustrate successful and unsuccessful matching cases and provide a visual complement to the numerical evaluation.

## Notes

- The HPatches dataset is not included in this repository.
- The experiments use a fixed subset of 30 scenes.
- The maximum number of requested keypoints per image is 500.
- The SIFT baseline and custom Harris-based method use the same retrieval evaluation protocol.
- Results may vary if different scenes, parameters, or matching thresholds are used.


## Disclaimer 1.0

It’s important to disclose the usage of AI help, such as LLM for code and DEEPL for translations. In particular the main method LLMs were used at the start was mainly as a guidance role to help find the appropriate documentation and reference documents in order to read what was needed in order to create the various scripts during the assignment. Then afterwards it helped in evaluating the scripts in either correcting guidance and or giving direct solutions to solve the problem as a form of reinforcement learning throughout the whole project, without that meaning that the AI did everything neither nothing at all. The LLM usage was deemed necessary by myself due to the stressing and time restricting nature of the project that would certainly take me more time to finish. Especially with time consuming tasks and particularly tasks that I found harder such creating the plots and figures, it generated the code that I needed to evaluate and see myself that it gets the job done. Lastly, it certainly helped in the visual comparison of results and data so that I would understand better. But to conclude even though it was of great help and guidance I certainly believe with more time on my hands, I could have done this project with appropriate quality of work.