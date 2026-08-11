import cv2
import os

video_path = "data/videos/Mom.webm"

output_folder = "dataset/Mom/images"
os.makedirs(output_folder, exist_ok=True)

cap = cv2.VideoCapture(video_path)

frame_count = 0
saved_count = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    # Save every 5th frame
    if frame_count % 5 == 0:

        filename = f"{output_folder}/img_{saved_count:03d}.jpg"

        cv2.imwrite(filename, frame)

        saved_count += 1

cap.release()

print("Total frames:", frame_count)
print("Saved frames:", saved_count)