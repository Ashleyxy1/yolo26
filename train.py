from ultralytics import YOLO

# Load a pretrained model
model = YOLO("./model/yolo26s.pt")

# Train the model on your custom dataset
model.train(data="./data/Sign Language.v1i.yolo26/data.yaml", 
            epochs=50, 
            imgsz=640)