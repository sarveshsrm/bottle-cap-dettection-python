import cv2
import joblib
from skimage.feature import hog

# ==========================================
# Load the trained model
# ==========================================
model = joblib.load("cap_model.pkl")

# ==========================================
# Enter the image path to test
# ==========================================
image_path = "dataset/open/open1.jpg"

# For closed bottle, use:
# image_path = "dataset/closed/closed1.jpg"

# ==========================================
# Read image in grayscale
# ==========================================
img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

# ==========================================
# Check image exists
# ==========================================
if img is None:
    print("Image not found!")
    exit()

# ==========================================
# Resize image
# Must be same as train.py
# ==========================================
img = cv2.resize(img, (128, 128))

# ==========================================
# Extract HOG features
# Must be EXACTLY same as train.py
# ==========================================
features = hog(img)

# ==========================================
# Show feature information
# ==========================================
print("Feature Length:", len(features))
print("Model Expects :", model.n_features_in_)

# ==========================================
# Convert to 2D array
# ==========================================
features = features.reshape(1, -1)

# ==========================================
# Predict
# ==========================================
prediction = model.predict(features)

# ==========================================
# Display Result
# ==========================================
if prediction[0] == 0:
    result = "Bottle Open"
else:
    result = "Bottle Closed"

print("--------------------------------")
print("Prediction :", result)
print("--------------------------------")

# ==========================================
# Show image
# ==========================================
display = cv2.imread(image_path)

cv2.putText(
    display,
    result,
    (20, 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 255, 0),
    2
)

cv2.imshow("Bottle Cap Detection", display)
cv2.waitKey(0)
cv2.destroyAllWindows()