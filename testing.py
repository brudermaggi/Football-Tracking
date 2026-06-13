from ultralytics import YOLO
import time


model = YOLO("dfl_dataset/model/yolov5.pt")  # initialize model


starttime = time.time()
results = model("dfl_dataset/dataset/testing/Screenshot 2026-04-30 105207.png")  # perform inference
stoptime = time.time()

zeit = stoptime - starttime
print(f"Verarbeitung hat {zeit} gedauert")
results[0].save("football_test.png")  # save results to file
print("Inference completed and results saved.")

time.sleep(60)
