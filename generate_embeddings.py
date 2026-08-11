import cv2
import os
import numpy as np
import pandas as pd

# -----------------------------
# Paths
# -----------------------------

DATASET_FOLDER = "dataset"
SFACE_MODEL = "models/face_recognition_sface_2021dec.onnx"
YUNET_MODEL = "models/face_detection_yunet_2023mar.onnx"

OUTPUT_FILE = "embeddings.csv"


# -----------------------------
# Load models
# -----------------------------

recognizer = cv2.FaceRecognizerSF.create(
    SFACE_MODEL,
    ""
)

print("✅ SFace loaded")


# -----------------------------
# Store embeddings
# -----------------------------

rows = []

total_images = 0
successful_images = 0


# -----------------------------
# Loop through members
# -----------------------------

for person_name in sorted(os.listdir(DATASET_FOLDER)):

    person_folder = os.path.join(
        DATASET_FOLDER,
        person_name,
        "images"
    )

    if not os.path.isdir(person_folder):
        continue

    print(f"\nProcessing: {person_name}")

    for filename in sorted(os.listdir(person_folder)):

        if not filename.lower().endswith(".jpg"):
            continue

        image_path = os.path.join(
            person_folder,
            filename
        )

        total_images += 1

        image = cv2.imread(image_path)

        if image is None:
            print(f"⚠️ Could not read: {filename}")
            continue

        height, width = image.shape[:2]


        # -----------------------------
        # Load YuNet for this image
        # -----------------------------

        detector = cv2.FaceDetectorYN.create(
            YUNET_MODEL,
            "",
            (width, height),
            0.5,
            0.3,
            5000
        )


        # -----------------------------
        # Detect face
        # -----------------------------

        _, faces = detector.detect(image)

        if faces is None or len(faces) != 1:

            print(
                f"⚠️ Skipping {filename}: "
                f"expected 1 face"
            )

            continue


        # -----------------------------
        # Align face
        # -----------------------------

        aligned_face = recognizer.alignCrop(
            image,
            faces[0]
        )


        # -----------------------------
        # Generate embedding
        # -----------------------------

        feature = recognizer.feature(
            aligned_face
        )


        # Convert (1,128) → (128,)
        embedding = feature.flatten()


        # -----------------------------
        # Create row
        # -----------------------------

        row = embedding.tolist()

        row.append(person_name)

        rows.append(row)

        successful_images += 1


# -----------------------------
# Create column names
# -----------------------------

feature_columns = [
    f"feature_{i}"
    for i in range(128)
]

columns = feature_columns + ["label"]


# -----------------------------
# Create DataFrame
# -----------------------------

df = pd.DataFrame(
    rows,
    columns=columns
)


# -----------------------------
# Save
# -----------------------------

df.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\n==============================")
print("Embedding generation complete")
print("==============================")

print(
    "Images found:",
    total_images
)

print(
    "Embeddings generated:",
    successful_images
)

print(
    "Dataset shape:",
    df.shape
)

print(
    "\nClass distribution:"
)

print(
    df["label"].value_counts()
)

print(
    f"\nSaved to: {OUTPUT_FILE}"
)