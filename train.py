from ultralytics import YOLO
import torch

# Check if CUDA is available
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")

# Load medium model
model = YOLO("weights_versions/nano_version1.0.pt")


# Train - reduced batch size for medium model
results = model.train(
    data="/home/suneel-reddy-sannala/Documents/edge_detection/dataset.yml",
    epochs=100,
    imgsz=640,
    batch=4,  # Reduced from 16 to 4
    patience=100,
    save=True,
    device=0
)