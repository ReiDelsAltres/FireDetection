import onnxruntime as ort
import numpy as np
import cv2

sess = ort.InferenceSession(r"C:\Projects\VisualStudio\FireDetection\yolov4-tiny.onnx")
inp = sess.get_inputs()[0]

# Extract real frame from fire video
cap = cv2.VideoCapture(r"C:\Projects\VisualStudio\FireDetection\bin\Debug\net10.0\15305564_1920_1080_60fps.mp4")
for _ in range(60):  # skip to 1 second
    cap.read()
ret, frame = cap.read()
cap.release()
print(f"Frame shape: {frame.shape}")

# Preprocess: resize, BGR->RGB, normalize, NCHW
resized = cv2.resize(frame, (416, 416))
rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
blob = rgb.astype(np.float32) / 255.0
blob = blob.transpose(2, 0, 1)[np.newaxis, ...]  # NCHW
print(f"Blob shape: {blob.shape} min={blob.min():.4f} max={blob.max():.4f}")

outs = sess.run(None, {inp.name: blob})

COCO_CLASSES = [
    "person","bicycle","car","motorbike","aeroplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
    "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
    "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
    "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
    "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair",
    "sofa","pottedplant","bed","diningtable","toilet","tvmonitor","laptop","mouse",
    "remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator",
    "book","clock","vase","scissors","teddy bear","hair drier","toothbrush"
]

print("\n--- Detection results (confidence > 0.01) ---")
for i, o in enumerate(outs):
    grid_h, grid_w = o.shape[2], o.shape[3]
    print(f"\nOutput[{i}] grid={grid_h}x{grid_w}")
    for a in range(3):
        obj_ch = a * 85 + 4
        raw_obj = o[0, obj_ch, :, :]
        sigmoid_obj = 1 / (1 + np.exp(-raw_obj))
        cls_start = a * 85 + 5
        cls_end = a * 85 + 85
        cls_raw = o[0, cls_start:cls_end, :, :]
        cls_sigmoid = 1 / (1 + np.exp(-cls_raw))
        max_cls_per_cell = cls_sigmoid.max(axis=0)
        best_cls_per_cell = cls_sigmoid.argmax(axis=0)
        conf_per_cell = sigmoid_obj * max_cls_per_cell

        top_conf = conf_per_cell.max()
        if top_conf > 0.01:
            idx = np.unravel_index(conf_per_cell.argmax(), conf_per_cell.shape)
            cls_id = best_cls_per_cell[idx]
            cls_name = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else f"class_{cls_id}"
            print(f"  Anchor {a}: conf={top_conf:.4f} obj={sigmoid_obj[idx]:.4f} class={cls_name}({cls_id}) at grid({idx[0]},{idx[1]})")
        else:
            print(f"  Anchor {a}: max_conf={top_conf:.6f} (below threshold)")

    # Overall max
    all_obj = []
    for a in range(3):
        obj_ch = a * 85 + 4
        raw_obj = o[0, obj_ch, :, :]
        sigmoid_obj = 1 / (1 + np.exp(-raw_obj))
        all_obj.append(sigmoid_obj)
    all_obj = np.stack(all_obj)
    print(f"  Overall max objectness: {all_obj.max():.6f}")
