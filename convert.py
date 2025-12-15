from ultralytics import YOLO

model = YOLO("weights_versions/nano_version1.1.pt")



# Or FP32 (full precision, larger file)
model.export(format="tflite")