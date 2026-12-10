import cv2
import numpy as np
import os
import glob
import re
import matplotlib.pyplot as plt

INPUT_DIR = 'ASS4-DATA'
OUTPUT_DIR = 'output_results'

folders = [
    '01_Background',
    '02_Grayscale',
    '03_Foreground_Mask',
    '04_Morph_Manual_Result',
    '05_Morph_OpenCV_Result',
    '06_Morph_Comparison',
    '07_Ball_Detected'
]
for folder in folders:
    os.makedirs(os.path.join(OUTPUT_DIR, folder), exist_ok=True)

image_paths = []
for ext in ('*.jpg', '*.jpeg', '*.png', '*.bmp'):
    image_paths.extend(glob.glob(os.path.join(INPUT_DIR, ext)))

def extract_number(filename):
    numbers = re.findall(r'\d+', os.path.basename(filename))
    return int(numbers[0]) if numbers else 0

image_paths = sorted(image_paths, key=extract_number)

if not image_paths:
    print(f"Error: No images found in {INPUT_DIR}")
    exit()

print(f"Loaded {len(image_paths)} frames.")

first_frame = cv2.imread(image_paths[0])
h, w, _ = first_frame.shape


print("Step 1: Extracting Background...")
bg_frame_count = min(5, len(image_paths))  
sum_bg = np.zeros((h, w), dtype=np.float64)

for i in range(bg_frame_count):
    img = cv2.imread(image_paths[i])
    if img.shape != (h, w, 3):
        img = cv2.resize(img, (w, h))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sum_bg += gray

background_gray = (sum_bg / bg_frame_count).astype(np.uint8)
cv2.imwrite(os.path.join(OUTPUT_DIR, '01_Background', 'background_gray.jpg'), background_gray)

def manual_erode(img, kernel):
    """Manual implementation of Erosion"""
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant', constant_values=255)
    result = np.zeros_like(img)
    for i in range(kh):
        for j in range(kw):
            shifted = padded[i:i+h, j:j+w]
            if i == 0 and j == 0:
                result = shifted.copy()
            else:
                result = np.minimum(result, shifted)
    return result

def manual_dilate(img, kernel):
    """Manual implementation of Dilation"""
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2
    padded = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant', constant_values=0)
    result = np.zeros_like(img)
    for i in range(kh):
        for j in range(kw):
            shifted = padded[i:i+h, j:j+w]
            if i == 0 and j == 0:
                result = shifted.copy()
            else:
                result = np.maximum(result, shifted)
    return result

kernel = np.ones((3, 3), np.uint8)

frame_numbers = []
x_coords = []
y_coords = []


print("Setting up video writer...")
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
fps = 5 
video_path = os.path.join(OUTPUT_DIR, 'ball_tracking_slowmo.mp4')
video_writer = cv2.VideoWriter(video_path, fourcc, fps, (w, h))


print("Processing frames...")
for idx, path in enumerate(image_paths):
    frame_num = idx + 1  
    frame_bgr = cv2.imread(path)
    if frame_bgr.shape != (h, w, 3):
        frame_bgr = cv2.resize(frame_bgr, (w, h))
    
    frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(os.path.join(OUTPUT_DIR, '02_Grayscale', f'gray_{frame_num:03d}.jpg'), frame_gray)

    diff = cv2.absdiff(frame_gray, background_gray)
    _, fg_mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
    cv2.imwrite(os.path.join(OUTPUT_DIR, '03_Foreground_Mask', f'fg_{frame_num:03d}.jpg'), fg_mask)
    
    manual_eroded = manual_erode(fg_mask, kernel)
    manual_cleaned = manual_dilate(manual_eroded, kernel)
    cv2.imwrite(os.path.join(OUTPUT_DIR, '04_Morph_Manual_Result', f'clean_man_{frame_num:03d}.jpg'), manual_cleaned)
    
    cv2_cleaned = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    cv2.imwrite(os.path.join(OUTPUT_DIR, '05_Morph_OpenCV_Result', f'clean_cv_{frame_num:03d}.jpg'), cv2_cleaned)
    
    comparison = np.hstack((manual_cleaned, cv2_cleaned))
    cv2.putText(comparison, "Manual Result", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(comparison, "OpenCV Result", (w + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.imwrite(os.path.join(OUTPUT_DIR, '06_Morph_Comparison', f'compare_{frame_num:03d}.jpg'), comparison)

  
    contours, _ = cv2.findContours(manual_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detected_frame = frame_bgr.copy() 
    
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        if area > 50: 
            M = cv2.moments(largest_contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                
                frame_numbers.append(frame_num)
                x_coords.append(cx)
                y_coords.append(cy)
                
                (x, y), radius = cv2.minEnclosingCircle(largest_contour)
                cv2.circle(detected_frame, (int(x), int(y)), int(radius), (0, 255, 0), 2)
                cv2.circle(detected_frame, (cx, cy), 3, (0, 0, 255), -1)
                cv2.putText(detected_frame, f"({cx},{cy})", (cx - 20, cy - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.imwrite(os.path.join(OUTPUT_DIR, '07_Ball_Detected', f'detected_{frame_num:03d}.jpg'), detected_frame)
    
    video_writer.write(detected_frame)

video_writer.release()
print(f"Slow-motion video saved at: {video_path}")


print("Plotting trajectory...")
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

all_coords = x_coords + y_coords
if all_coords:
    global_min = min(all_coords) - 10
    global_max = max(all_coords) + 10
else:
    global_min, global_max = 0, 200

# X-Coordinate Plot
ax1.plot(frame_numbers, x_coords, marker='o', color='b', linestyle='-')
ax1.set_title('X-Coordinate of Ball Center vs Frame Number (Same Scale as Y)')
ax1.set_xlabel('Frame Number')
ax1.set_ylabel('X Coordinate (pixels)')
ax1.set_ylim(global_max, global_min)  
ax1.grid(True)

# Y-Coordinate Plot
ax2.plot(frame_numbers, y_coords, marker='o', color='r', linestyle='-')
ax2.set_title('Y-Coordinate of Ball Center vs Frame Number (Same Scale as X)')
ax2.set_xlabel('Frame Number')
ax2.set_ylabel('Y Coordinate (pixels)')
ax2.set_ylim(global_max, global_min) 
ax2.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'trajectory_plot.png'))
plt.show()

print(f"All steps completed successfully! Check the '{OUTPUT_DIR}' folder for results.")