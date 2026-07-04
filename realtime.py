import cv2
import joblib
from skimage.feature import hog

# Load trained model
model = joblib.load("cap_model.pkl")

# Open webcam
cap = cv2.VideoCapture(0)

# Check camera
if not cap.isOpened():
    print("Cannot open camera")
    exit()

print("Press Q to quit.")

while True:

    # Capture frame
    ret, frame = cap.read()

    if not ret:
        print("Failed to capture frame")
        break

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Resize image
    gray = cv2.resize(gray, (128, 128))

    # Extract HOG features
    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=False
    )

    # Reshape features
    features = features.reshape(1, -1)

    # Predict
    prediction = model.predict(features)

    # Display result
    if prediction[0] == 0:
        text = "Bottle Open"
    else:
        text = "Bottle Closed"

    # Draw prediction on frame
    cv2.putText(
        frame,
        text,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Show frame
    cv2.imshow("Bottle Cap Detection", frame)

    # Exit when Q is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()