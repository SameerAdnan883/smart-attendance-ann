import cv2

MODEL_PATH = "models/face_detection_yunet_2023mar.onnx"
IMAGE_PATH = "dataset/Aman/images/frame_0.jpg"

# Load image
image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

height, width = image.shape[:2]

# Create YuNet detector
detector = cv2.FaceDetectorYN.create(
    MODEL_PATH,
    "",
    (width, height),
    0.5,
    0.3,
    5000
)

# Detect faces
_, faces = detector.detect(image)

if faces is None:
    print("❌ No face detected")
else:
    print(f"✅ Faces detected: {len(faces)}")

    for face in faces:

        x, y, w, h = face[:4].astype(int)

        print(
            f"Face → x={x}, y={y}, "
            f"width={w}, height={h}"
        )

        # Draw bounding box
        cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

cv2.imwrite(
    "yunet_test_result.jpg",
    image
)

print("Saved: yunet_test_result.jpg")