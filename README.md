# 🎾 Moving Object Detection and Trajectory Tracking

This project is an implementation of classical computer vision techniques to detect a moving object (a ball) in a sequence of frames, track its center, plot its trajectory, and generate a slow-motion video of the tracking process. 

This project was developed as **Assignment #4** for the Image Processing course. It strictly adheres to classical image processing methods and **does not use any Machine Learning (ML) algorithms**.

## ✨ Features

- **Background Extraction:** Computes a clean background image using the arithmetic mean of the first 5 frames.
- **Foreground Detection:** Uses absolute difference and thresholding to isolate the moving object.
- **Manual Morphological Operations:** Implements `Erosion` and `Dilation` (Opening) from scratch using NumPy matrix operations, without relying on OpenCV's built-in morphology functions.
- **Comparison:** Compares the manual morphological results with OpenCV's standard functions side-by-side.
- **Ball Localization:** Uses Image Moments to find the exact center of mass (centroid) of the ball in each frame.
- **Trajectory Visualization:** Plots the X and Y coordinates of the ball across frames using `Matplotlib`, with **identical Y-axis scales** for both plots to prove the minimal horizontal movement.
- **Slow-Motion Video Generation:** Compiles the annotated frames into a slow-motion `.mp4` video (5 FPS) for easy visual inspection and pausing.

## 📁 Project Structure

- `ASS4-DATA/`: Directory containing the input frames (e.g., `1.jpg`, `2.jpg`, ...).
- `main.py`: The main Python script to run the pipeline.
- `output_results/`: Directory generated automatically after running the code. It contains:
  - `01_Background/`: Extracted background image.
  - `02_Grayscale/`: Grayscale versions of input frames.
  - `03_Foreground_Mask/`: Raw binary masks of the moving object.
  - `04_Morph_Manual_Result/`: Cleaned masks using manually implemented morphology.
  - `05_Morph_OpenCV_Result/`: Cleaned masks using OpenCV.
  - `06_Morph_Comparison/`: Side-by-side comparison of manual vs. OpenCV results.
  - `07_Ball_Detected/`: Original frames with the detected ball circled.
  - `ball_tracking_slowmo.mp4`: The final slow-motion tracking video.
  - `trajectory_plot.png`: The X and Y coordinate trajectory plots.

## 🛠️ Prerequisites

Make sure you have Python 3.x installed. Install the required libraries using:

```bash
pip install opencv-python numpy matplotlib
