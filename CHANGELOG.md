
# Changelog

All notable changes to this project are documented in this file.

## [Unreleased]

### Fixed

- Fixed image path handling by using absolute paths based on the project directory.
- Fixed image loading errors by checking whether OpenCV successfully reads each image.
- Fixed global variable dependency in manual erosion and dilation functions.
- Fixed morphological operation initialization for erosion and dilation.
- Fixed kernel processing to ignore inactive (zero-valued) kernel elements.
- Fixed X-coordinate plot orientation. The X-axis now uses the normal coordinate direction.
- Added validation for morphological kernels.

### Improved

- Improved image loading by skipping corrupted or unreadable image files.
- Improved video output reliability by checking VideoWriter initialization.
- Improved resource management by closing Matplotlib figures after plotting.
- Improved code organization by separating project settings and processing stages more clearly.

### Preserved

The original computer vision algorithm and its main functionality remain unchanged:

- Background extraction using the average of the first five frames.
- Grayscale conversion.
- Background subtraction using absolute difference.
- Binary thresholding.
- Manual morphological opening using NumPy.
- OpenCV morphological opening.
- Comparison between manual and OpenCV results.
- Contour detection.
- Ball center calculation using image moments.
- Ball visualization using enclosing circles.
- Slow-motion video generation.
- Ball trajectory plotting.

## Notes

- The original largest-contour selection strategy has been preserved.
- No machine learning or deep learning algorithms have been introduced.
- No new tracking or motion prediction features have been added.
