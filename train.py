import cv2
import joblib
from skimage.feature import hog

# -----------------------------
# Load trained model
# -----------------------------
model = joblib.load("cap_model.pkl")

# -----------------------------
# Open webcam
# -----------------------------
cap = cv2.VideoCapture(0)

# Check if camera opened successfully
if not cap.isOpened():
    print("Cannot open camera")
    exit()

print("Press Q to quit.")

# -----------------------------
# Start webcam loop
# -----------------------------
while True:

    # Capture one frame
    ret, frame = cap.read()

    if not ret:
        print("Failed to capture frame")
        break

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Resize image (same as train.py)
    gray = cv2.resize(gray, (128, 128))

    # Extract HOG features
    # IMPORTANT: Same as train.py
    features = hog(gray)

    # Check feature length (optional)
    # print("Feature Length:", len(features))

    # Reshape for prediction
    features = features.reshape(1, -1)

    # Predict
    prediction = model.predict(features)

    # Convert prediction to text
    if prediction[0] == 0:
        text = "Bottle Open"
    else:
        text = "Bottle Closed"

    # Display prediction
    cv2.putText(
        frame,
        text,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Show webcam
    cv2.imshow("Bottle Cap Detection", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -----------------------------
# Release resources
# -----------------------------
cap.release()
cv2.destroyAllWindows()