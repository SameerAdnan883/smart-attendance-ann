import cv2

YUNET_MODEL = "models/face_detection_yunet_2023mar.onnx"
SFACE_MODEL = "models/face_recognition_sface_2021dec.onnx"

IMAGE_PATH = "dataset/Aman/images/face_014.jpg"


# -----------------------------
# Load image
# -----------------------------

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(
        f"Image not found: {IMAGE_PATH}"
    )

height, width = image.shape[:2]

print("Image loaded:", image.shape)


# -----------------------------
# Load YuNet
# -----------------------------

detector = cv2.FaceDetectorYN.create(
    YUNET_MODEL,
    "",
    (width, height),
    0.5,
    0.3,
    5000
)

print("✅ YuNet loaded")


# -----------------------------
# Detect face
# -----------------------------

_, faces = detector.detect(image)


if faces is None or len(faces) == 0:

    raise RuntimeError(
        "❌ No face detected"
    )

print(
    f"✅ Faces detected: {len(faces)}"
)


# -----------------------------
# Load SFace
# -----------------------------

recognizer = cv2.FaceRecognizerSF.create(
    SFACE_MODEL,
    ""
)

print("✅ SFace loaded")


# -----------------------------
# Align and crop face
# -----------------------------

aligned_face = recognizer.alignCrop(
    image,
    faces[0]
)

print(
    "Aligned face:",
    aligned_face.shape
)


# -----------------------------
# Extract embedding
# -----------------------------

feature = recognizer.feature(
    aligned_face
)

print(
    "✅ Embedding generated!"
)

print(
    "Embedding shape:",
    feature.shape
)

print(
    "Embedding dtype:",
    feature.dtype
)

print(
    "First 10 values:",
    feature[0][:10]
)