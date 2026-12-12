import cv2
import numpy as np
import os
import glob
import re
import matplotlib.pyplot as plt

# ==========================================
# 1. PROJECT PATHS AND SETTINGS
# ==========================================

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_DIR = os.path.join(PROJECT_DIR, "ASS4-DATA")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "output_results")

BACKGROUND_FRAMES = 5
THRESHOLD_VALUE = 25
MIN_CONTOUR_AREA = 50
FPS = 5

KERNEL = np.ones((3, 3), dtype=np.uint8)

FOLDERS = [
    "01_Background",
    "02_Grayscale",
    "03_Foreground_Mask",
    "04_Morph_Manual_Result",
    "05_Morph_OpenCV_Result",
    "06_Morph_Comparison",
    "07_Ball_Detected",
]


# ==========================================
# 2. CREATE OUTPUT DIRECTORIES
# ==========================================

for folder in FOLDERS:
    os.makedirs(os.path.join(OUTPUT_DIR, folder), exist_ok=True)


# ==========================================
# 3. LOAD AND SORT IMAGES
# ==========================================

image_paths = []

for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
    image_paths.extend(glob.glob(os.path.join(INPUT_DIR, ext)))


def extract_number(filename):
    numbers = re.findall(r"\d+", os.path.basename(filename))
    return int(numbers[0]) if numbers else 0


image_paths.sort(key=extract_number)

if not image_paths:
    raise FileNotFoundError(f"No images found in: {INPUT_DIR}")


# Read images safely
valid_images = []

for path in image_paths:
    image = cv2.imread(path)

    if image is None:
        print(f"Warning: Could not read image: {path}")
        continue

    valid_images.append((path, image))


if not valid_images:
    raise RuntimeError("No valid images could be loaded.")


print(f"Loaded {len(valid_images)} valid frames.")


# ==========================================
# 4. GET FRAME DIMENSIONS
# ==========================================

first_frame = valid_images[0][1]

h, w = first_frame.shape[:2]


def resize_if_needed(image):
    if image.shape[:2] != (h, w):
        image = cv2.resize(image, (w, h))

    return image


# ==========================================
# 5. BACKGROUND EXTRACTION
# ==========================================

print("Step 1: Extracting Background...")

bg_frame_count = min(BACKGROUND_FRAMES, len(valid_images))

sum_bg = np.zeros((h, w), dtype=np.float64)

for i in range(bg_frame_count):
    img = resize_if_needed(valid_images[i][1])
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sum_bg += gray


background_gray = (sum_bg / bg_frame_count).astype(np.uint8)


cv2.imwrite(os.path.join(OUTPUT_DIR, "01_Background", "background_gray.jpg"), background_gray)

# ==========================================
# 6. MANUAL MORPHOLOGICAL OPERATIONS
# ==========================================


def validate_kernel(kernel):

    if kernel.ndim != 2 or kernel.size == 0:
        raise ValueError("Kernel must be a non-empty 2D array.")

    if kernel.shape[0] % 2 == 0 or kernel.shape[1] % 2 == 0:
        raise ValueError("Kernel dimensions must be odd.")

    if not np.any(kernel):
        raise ValueError("Kernel must contain at least one active element.")


def manual_erode(img, kernel):
    validate_kernel(kernel)
    height, width = img.shape
    kh, kw = kernel.shape
    pad_h = kh // 2
    pad_w = kw // 2
    padded = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode="constant", constant_values=255)
    result = np.full_like(img, 255)
    for i in range(kh):
        for j in range(kw):
            if kernel[i, j] == 0:
                continue
            shifted = padded[i : i + height, j : j + width]
            result = np.minimum(result, shifted)
    return result


def manual_dilate(img, kernel):

    validate_kernel(kernel)

    height, width = img.shape

    kh, kw = kernel.shape

    pad_h = kh // 2
    pad_w = kw // 2

    padded = np.pad(
        img, ((pad_h, pad_h), (pad_w, pad_w)), mode="constant", constant_values=0
    )

    result = np.zeros_like(img)

    for i in range(kh):
        for j in range(kw):

            if kernel[i, j] == 0:
                continue

            shifted = padded[i : i + height, j : j + width]

            result = np.maximum(result, shifted)

    return result


# ==========================================
# 7. INITIALIZE TRACKING DATA
# ==========================================

frame_numbers = []
x_coords = []
y_coords = []


# ==========================================
# 8. VIDEO WRITER
# ==========================================

print("Setting up video writer...")

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

video_path = os.path.join(OUTPUT_DIR, "ball_tracking_slowmo.mp4")

video_writer = cv2.VideoWriter(video_path, fourcc, FPS, (w, h))

if not video_writer.isOpened():
    raise RuntimeError(
        "Could not initialize video writer. "
        "Check OpenCV codec support and output path.")


# ==========================================
# 9. PROCESS FRAMES
# ==========================================

print("Processing frames...")

for idx, (path, original_image) in enumerate(valid_images):

    frame_num = idx + 1

    frame_bgr = resize_if_needed(original_image.copy())

    # --------------------------------------
    # Grayscale
    # --------------------------------------

    frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    cv2.imwrite(os.path.join(OUTPUT_DIR, "02_Grayscale", f"gray_{frame_num:03d}.jpg"),frame_gray,)

    # --------------------------------------
    # Background Subtraction
    # --------------------------------------

    diff = cv2.absdiff(frame_gray, background_gray)

    _, fg_mask = cv2.threshold(diff, THRESHOLD_VALUE, 255, cv2.THRESH_BINARY)

    cv2.imwrite(
        os.path.join(OUTPUT_DIR, "03_Foreground_Mask", f"fg_{frame_num:03d}.jpg"),
        fg_mask,
    )

    # --------------------------------------
    # Manual Morphological Opening
    # --------------------------------------

    manual_eroded = manual_erode(fg_mask, KERNEL)

    manual_cleaned = manual_dilate(manual_eroded, KERNEL)

    cv2.imwrite(
        os.path.join(
            OUTPUT_DIR, "04_Morph_Manual_Result", f"clean_man_{frame_num:03d}.jpg"
        ),
        manual_cleaned,
    )

    # --------------------------------------
    # OpenCV Morphological Opening
    # --------------------------------------

    cv2_cleaned = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, KERNEL)

    cv2.imwrite(
        os.path.join(
            OUTPUT_DIR, "05_Morph_OpenCV_Result", f"clean_cv_{frame_num:03d}.jpg"
        ),
        cv2_cleaned,
    )

    # --------------------------------------
    # Comparison
    # --------------------------------------

    comparison = np.hstack((manual_cleaned, cv2_cleaned))

    cv2.putText(
        comparison, "Manual Result", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 2
    )

    cv2.putText(
        comparison, "OpenCV Result", (w + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, 255, 2
    )

    cv2.imwrite(
        os.path.join(OUTPUT_DIR, "06_Morph_Comparison", f"compare_{frame_num:03d}.jpg"),
        comparison,
    )

    # --------------------------------------
    # Contour Detection
    # --------------------------------------

    contours, _ = cv2.findContours(
        manual_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    detected_frame = frame_bgr.copy()

    if contours:

        largest_contour = max(contours, key=cv2.contourArea)

        area = cv2.contourArea(largest_contour)

        if area > MIN_CONTOUR_AREA:

            moments = cv2.moments(largest_contour)

            if moments["m00"] != 0:

                cx = int(moments["m10"] / moments["m00"])

                cy = int(moments["m01"] / moments["m00"])

                frame_numbers.append(frame_num)
                x_coords.append(cx)
                y_coords.append(cy)

                (x, y), radius = cv2.minEnclosingCircle(largest_contour)

                cv2.circle(
                    detected_frame, (int(x), int(y)), int(radius), (0, 255, 0), 2
                )

                cv2.circle(detected_frame, (cx, cy), 3, (0, 0, 255), -1)

                cv2.putText(
                    detected_frame,
                    f"({cx},{cy})",
                    (cx - 20, cy - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )

    # --------------------------------------
    # Save Detection Result
    # --------------------------------------

    cv2.imwrite(
        os.path.join(OUTPUT_DIR, "07_Ball_Detected", f"detected_{frame_num:03d}.jpg"),
        detected_frame,
    )

    video_writer.write(detected_frame)


video_writer.release()

print(f"Slow-motion video saved at: {video_path}")


# ==========================================
# 10. TRAJECTORY PLOTTING
# ==========================================

print("Plotting trajectory...")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))


all_coords = x_coords + y_coords

if all_coords:

    global_min = min(all_coords) - 10
    global_max = max(all_coords) + 10

else:

    global_min = 0
    global_max = 200


# X Coordinate Plot

ax1.plot(frame_numbers, x_coords, marker="o", color="b", linestyle="-")

ax1.set_title("X-Coordinate of Ball Center vs Frame Number")

ax1.set_xlabel("Frame Number")
ax1.set_ylabel("X Coordinate (pixels)")

# X axis values should increase normally
ax1.set_ylim(global_min, global_max)

ax1.grid(True)


# Y Coordinate Plot

ax2.plot(frame_numbers, y_coords, marker="o", color="r", linestyle="-")

ax2.set_title("Y-Coordinate of Ball Center vs Frame Number")

ax2.set_xlabel("Frame Number")
ax2.set_ylabel("Y Coordinate (pixels)")

# Image Y coordinates increase downward
ax2.set_ylim(global_max, global_min)

ax2.grid(True)


plt.tight_layout()

plt.savefig(os.path.join(OUTPUT_DIR, "trajectory_plot.png"))

plt.show()

plt.close(fig)


# ==========================================
# 11. FINISH
# ==========================================

print(
    f"All steps completed successfully! "
    f"Check the '{OUTPUT_DIR}' folder for results."
)
