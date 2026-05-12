import requests
import numpy as np
import cv2
import io

# Create a dummy image with some text
img = np.ones((500, 500, 3), dtype=np.uint8) * 255
cv2.putText(img, "Service Center", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
cv2.putText(img, "Total Rs. 5000", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

# Encode to jpg
_, buf = cv2.imencode('.jpg', img)

response = requests.post(
    "http://localhost:8000/extract",
    files={"file": ("dummy.jpg", buf.tobytes(), "image/jpeg")}
)

print(response.status_code)
print(response.text)
