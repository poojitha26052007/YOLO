from ultralytics import YOLO
import matplotlib.pyplot as plt
import os

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Your image file
image_path = "image.png.jpg"

# Check if image exists
if not os.path.exists(image_path):
    raise FileNotFoundError(f"Image not found: {image_path}")

# Perform object detection
results = model(image_path)

# Display results
result_image = results[0].plot()

plt.imshow(result_image)
plt.axis("off")
plt.show()