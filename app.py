from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import os
import joblib
from tensorflow.keras.models import load_model
from datetime import datetime
import csv

app = Flask(__name__)

DATASET_FOLDER = "dataset"
MODEL_PATH = "models/face_detection_yunet_2023mar.onnx"
ATTENDANCE_FILE = "attendance.csv"

last_prediction = None
prediction_count = 0

def mark_attendance(name):

    today = datetime.now().strftime("%Y-%m-%d")
    current_time = datetime.now().strftime("%H:%M:%S")

    # Create file with header if it doesn't exist
    if not os.path.exists(ATTENDANCE_FILE):

        with open(
            ATTENDANCE_FILE,
            "w",
            newline=""
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "Name",
                "Date",
                "Time"
            ])

    # Check if already marked today
    with open(
        ATTENDANCE_FILE,
        "r",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            if (
                row["Name"] == name
                and row["Date"] == today
            ):

                return False

    # Mark attendance
    with open(
        ATTENDANCE_FILE,
        "a",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            name,
            today,
            current_time
        ])

    return True

os.makedirs(DATASET_FOLDER, exist_ok=True)

# Load YuNet once when the application starts
detector = cv2.FaceDetectorYN.create(
    MODEL_PATH,
    "",
    (640, 480),
    0.5,
    0.3,
    5000
)


SFACE_MODEL = "models/face_recognition_sface_2021dec.onnx"

recognizer = cv2.FaceRecognizerSF.create(
    SFACE_MODEL,
    ""
)

ann_model = load_model(
    "attendance_ann.keras"
)

scaler = joblib.load(
    "scaler.pkl"
)

label_encoder = joblib.load(
    "label_encoder.pkl"
)


@app.route("/")
def home():
    return render_template("register.html")

@app.route("/attendance")
def attendance():
    return render_template("attendance.html")

@app.route("/records")
def records():

    attendance_data = []

    if os.path.exists(ATTENDANCE_FILE):

        with open(
            ATTENDANCE_FILE,
            "r",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            attendance_data = list(reader)

    return render_template(
        "records.html",
        attendance=attendance_data
    )

@app.route("/check_member", methods=["POST"])
def check_member():

    name = request.form["name"].strip()

    member_folder = os.path.join(
        DATASET_FOLDER,
        name,
        "images"
    )

    if os.path.exists(member_folder):

        existing_images = [
            file for file in os.listdir(member_folder)
            if file.lower().endswith(".jpg")
        ]

        if len(existing_images) > 0:

            return jsonify({
                "exists": True,
                "message": "Member already registered ❌"
            })

    return jsonify({
        "exists": False,
        "message": "New member ✅"
    })


@app.route("/recognize", methods=["POST"])
def recognize():

    image_file = request.files["image"]

    # Read image
    image_bytes = image_file.read()

    image_array = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    frame = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if frame is None:
        return jsonify({
            "message": "Invalid image ❌"
        })

    height, width = frame.shape[:2]

    # -----------------------------
    # YuNet
    # -----------------------------

    detector.setInputSize(
        (width, height)
    )

    _, faces = detector.detect(frame)

    if faces is None:
        return jsonify({
            "message": "No face detected ❌"
        })

    if len(faces) > 1:
        return jsonify({
            "message": "Multiple faces detected ❌"
        })

    # -----------------------------
    # SFace
    # -----------------------------

    face = faces[0]

    aligned_face = recognizer.alignCrop(
        frame,
        face
    )

    feature = recognizer.feature(
        aligned_face
    )

    embedding = feature.flatten()

    # -----------------------------
    # Scaling
    # -----------------------------

    embedding_scaled = scaler.transform(
        embedding.reshape(1, -1)
    )

    # -----------------------------
    # ANN Prediction
    # -----------------------------

    probabilities = ann_model.predict(
        embedding_scaled,
        verbose=0
    )

    predicted_class = np.argmax(
        probabilities,
        axis=1
    )[0]

    confidence = float(
        probabilities[0][predicted_class]
    )

    # -----------------------------
    # Convert class → name
    # -----------------------------

    predicted_name = label_encoder.inverse_transform(
        [predicted_class]
    )[0]

    # -----------------------------
    # Confidence check
    # -----------------------------

    if confidence < 0.70:

        return jsonify({
            "message": "Unknown person ❓"
        })

    # -----------------------------
    # 5-Frame Confirmation
    # -----------------------------

    global last_prediction, prediction_count

    if predicted_name == last_prediction:
        prediction_count += 1
    else:
        last_prediction = predicted_name
        prediction_count = 1


    # Not confirmed yet
    if prediction_count < 5:

        return jsonify({
            "message":
                f"👤 {predicted_name} | "
                f"Confidence: {confidence * 100:.1f}% | "
                f"Confirming {prediction_count}/5"
        })


    # -----------------------------
    # Mark Attendance
    # -----------------------------

    attendance_marked = mark_attendance(
        predicted_name
    )

    if attendance_marked:

        message = (
            f"👤 {predicted_name} | "
            f"Confidence: {confidence * 100:.1f}% | "
            f"✅ Attendance Marked"
        )

    else:

        message = (
            f"👤 {predicted_name} | "
            f"Confidence: {confidence * 100:.1f}% | "
            f"✅ Already Present Today"
        )


    return jsonify({
        "message": message
    })

    if attendance_marked:

        message = (
            f"👤 {predicted_name} | "
            f"Confidence: {confidence * 100:.1f}% | "
            f"✅ Attendance Marked"
        )

    else:

        message = (
            f"👤 {predicted_name} | "
            f"Confidence: {confidence * 100:.1f}% | "
            f"✅ Already Present Today"
        )


    return jsonify({
        "message": message
    })


@app.route("/capture", methods=["POST"])
def capture():

    name = request.form["name"]
    image_file = request.files["image"]

    # Read uploaded image
    image_bytes = image_file.read()

    image_array = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    frame = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if frame is None:
        return jsonify({
            "accepted": False,
            "message": "Invalid image"
        })

    # Update detector size according to actual image
    height, width = frame.shape[:2]

    detector.setInputSize((width, height))

    # Detect faces
    _, faces = detector.detect(frame)

    # ------------------------------------------------
    # CHECK 1: Exactly one face
    # ------------------------------------------------

    if faces is None or len(faces) != 1:

        if faces is None:
            message = "No face detected ❌"
        else:
            message = "Multiple faces detected ❌"

        return jsonify({
            "accepted": False,
            "message": message
        })

    # Get face information
    face = faces[0]

    x, y, w, h = face[:4].astype(int)

    confidence = float(face[-1])

    # ------------------------------------------------
    # CHECK 2: Face size
    # ------------------------------------------------

    if w < 100 or h < 100:

        return jsonify({
            "accepted": False,
            "message": "Move closer to camera 📷"
        })

    # ------------------------------------------------
    # CHECK 3: Blur detection
    # ------------------------------------------------

    face_crop = frame[
        max(0, y):min(height, y + h),
        max(0, x):min(width, x + w)
    ]

    if face_crop.size == 0:

        return jsonify({
            "accepted": False,
            "message": "Invalid face crop"
        })

    gray_face = cv2.cvtColor(
        face_crop,
        cv2.COLOR_BGR2GRAY
    )

    blur_score = cv2.Laplacian(
        gray_face,
        cv2.CV_64F
    ).var()

    # Initial threshold
    if blur_score < 50:

        return jsonify({
            "accepted": False,
            "message": "Image too blurry ❌"
        })

    # ------------------------------------------------
    # SAVE GOOD FACE
    # ------------------------------------------------

    member_folder = os.path.join(
        DATASET_FOLDER,
        name,
        "images"
    )

    os.makedirs(
        member_folder,
        exist_ok=True
    )

    existing_images = [
        file for file in os.listdir(member_folder)
        if file.lower().endswith(".jpg")
    ]

    image_number = len(existing_images)

    filename = f"face_{image_number:03d}.jpg"

    filepath = os.path.join(
        member_folder,
        filename
    )

    cv2.imwrite(
        filepath,
        face_crop
    )

    return jsonify({
        "accepted": True,
        "message": "Good face captured ✅",
        "confidence": round(confidence, 3),
        "blur_score": round(blur_score, 2),
        "count": image_number + 1
    })


if __name__ == "__main__":
    app.run(debug=True)