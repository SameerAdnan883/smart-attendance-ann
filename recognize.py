import cv2
import numpy as np
import joblib
from tensorflow.keras.models import load_model


# -----------------------------
# Paths
# -----------------------------

IMAGE_PATH = "dataset/Aman/images/face_014.jpg"

YUNET_MODEL = "models/face_detection_yunet_2023mar.onnx"
SFACE_MODEL = "models/face_recognition_sface_2021dec.onnx"

ANN_MODEL = "attendance_ann.keras"
SCALER_PATH = "scaler.pkl"
ENCODER_PATH = "label_encoder.pkl"


# -----------------------------
# Load models
# -----------------------------

detector = cv2.FaceDetectorYN.create(
    YUNET_MODEL,
    "",
    (640, 480),
    0.5,
    0.3,
    5000
)

recognizer = cv2.FaceRecognizerSF.create(
    SFACE_MODEL,
    ""
)

model = load_model(ANN_MODEL)

scaler = joblib.load(SCALER_PATH)

label_encoder = joblib.load(ENCODER_PATH)

print("✅ All models loaded")


# -----------------------------
# Load image
# -----------------------------

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(
        f"Image not found: {IMAGE_PATH}"
    )

height, width = image.shape[:2]

detector.setInputSize((width, height))


# -----------------------------
# Detect face
# -----------------------------

_, faces = detector.detect(image)

if faces is None or len(faces) != 1:

    raise ValueError(
        "Expected exactly one face"
    )

print("✅ Face detected")


# -----------------------------
# Align face
# -----------------------------

aligned_face = recognizer.alignCrop(
    image,
    faces[0]
)


# -----------------------------
# Generate SFace embedding
# -----------------------------

feature = recognizer.feature(
    aligned_face
)

embedding = feature.flatten()


# -----------------------------
# Scale embedding
# -----------------------------

embedding_scaled = scaler.transform(
    embedding.reshape(1, -1)
)


# -----------------------------
# ANN prediction
# -----------------------------

probabilities = model.predict(
    embedding_scaled,
    verbose=0
)

predicted_class = np.argmax(
    probabilities,
    axis=1
)[0]

confidence = probabilities[0][predicted_class]


# -----------------------------
# Convert class → name
# -----------------------------

predicted_name = label_encoder.inverse_transform(
    [predicted_class]
)[0]


print("\n==============================")
print("RECOGNITION RESULT")
print("==============================")

print("Person:", predicted_name)

print(
    "Confidence:",
    round(float(confidence) * 100, 2),
    "%"
)