from ultralytics import YOLO
import os

if __name__ == '__main__':
    # Fix für Speicherfragmentierung
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    model = YOLO("models/yolo26n.pt")

    results = model.train(
        data="dataset/data.yaml", 
        epochs=300, 
        imgsz=640, 
        device=0,
        batch=8,    # Reduziert Speicherverbrauch auf der GPU
        workers=0   # <--- WICHTIG: Verhindert den DataLoader-Absturz auf Windows
    ) 