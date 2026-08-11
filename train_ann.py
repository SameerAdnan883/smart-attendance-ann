import pandas as pd
import joblib

# Load embedding dataset
df = pd.read_csv("embeddings.csv")

# Features
X = df.drop("label", axis=1)

# Target
y = df["label"]

print("X shape:", X.shape)
print("y shape:", y.shape)

print("\nClasses:")
print(y.value_counts())


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTrain shape:")
print(X_train.shape)

print("\nTest shape:")
print(X_test.shape)

print("\nTraining classes:")
print(y_train.value_counts())

print("\nTesting classes:")
print(y_test.value_counts())

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

print("\nScaled train shape:")
print(X_train_scaled.shape)

print("\nScaled test shape:")
print(X_test_scaled.shape)


from sklearn.preprocessing import LabelEncoder

label_encoder = LabelEncoder()

y_train_encoded = label_encoder.fit_transform(y_train)

y_test_encoded = label_encoder.transform(y_test)

print("\nClasses:")
print(label_encoder.classes_)

print("\nEncoded training labels:")
print(y_train_encoded[:10])

print("\nEncoded testing labels:")
print(y_test_encoded[:10])


import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout


# -----------------------------
# Build ANN
# -----------------------------

model = Sequential([

    Dense(
        64,
        activation="relu",
        input_shape=(128,)
    ),

    Dropout(0.3),

    Dense(
        32,
        activation="relu"
    ),

    Dense(
        4,
        activation="softmax"
    )
])


# -----------------------------
# Compile ANN
# -----------------------------

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# -----------------------------
# Show architecture
# -----------------------------

model.summary()


# -----------------------------
# Train ANN
# -----------------------------

history = model.fit(
    X_train_scaled,
    y_train_encoded,
    validation_split=0.2,
    epochs=50,
    batch_size=16,
    verbose=1
)


# -----------------------------
# Evaluate ANN on test data
# -----------------------------

test_loss, test_accuracy = model.evaluate(
    X_test_scaled,
    y_test_encoded,
    verbose=0
)

print("\n==============================")
print("ANN TEST RESULTS")
print("==============================")

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)


# -----------------------------
# Predictions
# -----------------------------

import numpy as np

y_probability = model.predict(
    X_test_scaled,
    verbose=0
)

y_pred_encoded = np.argmax(
    y_probability,
    axis=1
)

y_pred = label_encoder.inverse_transform(
    y_pred_encoded
)

y_actual = label_encoder.inverse_transform(
    y_test_encoded
)


# -----------------------------
# Classification Report
# -----------------------------

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

print("\nClassification Report:")

print(
    classification_report(
        y_actual,
        y_pred
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_actual,
        y_pred
    )
)


# -----------------------------
# Save ANN + preprocessing
# -----------------------------

model.save("attendance_ann.keras")

joblib.dump(
    scaler,
    "scaler.pkl"
)

joblib.dump(
    label_encoder,
    "label_encoder.pkl"
)

print("\n==============================")
print("Models saved successfully ✅")
print("==============================")

print("attendance_ann.keras")
print("scaler.pkl")
print("label_encoder.pkl")