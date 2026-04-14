from ultralytics import YOLO


def main():
    model = YOLO("yolov8n.pt")

    model.train(
        data=r"C:\Projects\VisualStudio\FireDetection\fire_dataset.yaml",
        epochs=50,
        imgsz=416,
        batch=16,
        device="cuda:0",
        workers=4,
        project=r"C:\Projects\VisualStudio\FireDetection\runs",
        name="fire",
        exist_ok=True,
    )

    best = r"C:\Projects\VisualStudio\FireDetection\runs\fire\weights\best.pt"
    exported = YOLO(best).export(format="onnx", imgsz=416, opset=12)
    print(f"Done! ONNX model: {exported}")


if __name__ == "__main__":
    main()
