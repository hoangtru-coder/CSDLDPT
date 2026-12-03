# Bird Feature Extraction Specification

## 1. Overview
The system extracts image features for bird image representation and comparison.
Each image is represented by a 200-dimensional float32 feature vector.

## 2. Image Preprocessing
- Read the input image using OpenCV.
- Crop black padding using crop_black_padding().
- Generate a bird foreground mask using segment_bird_mask().
- Use the same cropped image and mask for all feature extraction methods.

## 3. HSV Features
- Convert the image from BGR to HSV.
- Calculate a 3D color histogram.
- Number of bins: 8 x 4 x 4.
- Total dimensions: 128.
- Normalize the histogram using L1 normalization.
- Use the bird mask when sufficient foreground pixels are available.

## 4. LBP Features
- Convert the image to grayscale.
- Use Uniform Local Binary Patterns.
- Number of neighbors (P): 8.
- Radius (R): 1.
- Number of histogram bins: 59.
- Normalize the histogram using L1 normalization.
- Use pixels inside the bird mask.

## 5. Hu Moments Features
- Calculate image moments from the binary bird mask.
- Extract 7 Hu Moments.
- Apply signed logarithmic transformation:
  - sign(x) * -log10(abs(x))
- Use epsilon = 1e-30 to handle values close to zero.
- Total dimensions: 7.

## 6. GLCM Features
- Convert the image to grayscale.
- Quantize grayscale values into 32 levels.
- Distances: 1, 2, 3.
- Directions: 0, 45, 90, 135 degrees.
- Calculate six properties:
  - Contrast
  - Dissimilarity
  - Homogeneity
  - ASM
  - Energy
  - Correlation
- Average the properties across valid GLCM matrices.
- Total dimensions: 6.

## 7. Feature Vector Layout

The final feature vector concatenates four feature groups in this order:

| Feature group | Dimensions | Position |
|---|---:|---|
| HSV | 128 | 1-128 |
| LBP | 59 | 129-187 |
| Hu Moments | 7 | 188-194 |
| GLCM | 6 | 195-200 |
| Total | 200 | 1-200 |

Data type: float32.

## 8. Output Validation
- Each image must produce exactly 200 feature values.
- All feature values must be finite.
- The CSV contains one image_name column and 200 feature columns.
- Histogram features are checked for L1 normalization.

## 9. Implementation Files
- hsv_feature.py: HSV feature extraction.
- lbp_feature.py: LBP feature extraction.
- hu_feature.py: Hu Moments extraction.
- glcm_feature.py: GLCM feature extraction.
- mask_utils.py: Image cropping and bird mask generation.
- extract_all_features.py: Complete feature extraction pipeline.
