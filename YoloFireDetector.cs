using OpenCvSharp;
using OpenCvSharp.Dnn;

namespace FireDetection;

/// <summary>
/// Detection result: bounding box + label + confidence.
/// </summary>
public readonly record struct Detection(Rect Box, string Label, float Confidence);

/// <summary>
/// YOLOv8 ONNX fire/smoke detector.
/// Output format: single tensor [1, 6, N] where 6 = cx,cy,w,h + 2 class scores.
/// </summary>
public sealed class YoloFireDetector : IDisposable
{
    private readonly Net _net;
    private readonly string[] _outputLayerNames;
    private readonly float _confidenceThreshold;
    private readonly float _nmsThreshold;
    private readonly int _inputWidth;
    private readonly int _inputHeight;

    private static readonly string[] ClassNames = ["fire", "smoke"];

    // Pre-allocated buffers — reused every frame to avoid GC pressure.
    private readonly List<Rect> _boxes = [];
    private readonly List<float> _confidences = [];
    private readonly List<int> _classIds = [];

    public YoloFireDetector(
        string modelPath,
        float confidenceThreshold = 0.4f,
        float nmsThreshold = 0.4f,
        int inputSize = 416)
    {
        _net = CvDnn.ReadNetFromOnnx(modelPath);
        _net.SetPreferableBackend(Backend.OPENCV);
        _net.SetPreferableTarget(Target.CPU);

        _outputLayerNames = _net.GetUnconnectedOutLayersNames()!;
        _confidenceThreshold = confidenceThreshold;
        _nmsThreshold = nmsThreshold;
        _inputWidth = inputSize;
        _inputHeight = inputSize;
    }

    /// <summary>
    /// Runs detection on a frame and returns detected fire/smoke regions.
    /// </summary>
    public List<Detection> Detect(Mat frame)
    {
        using var blob = CvDnn.BlobFromImage(
            frame,
            1.0 / 255.0,
            new Size(_inputWidth, _inputHeight),
            swapRB: true,
            crop: false);

        _net.SetInput(blob);

        using var output = _net.Forward(_outputLayerNames[0]);

        _boxes.Clear();
        _confidences.Clear();
        _classIds.Clear();

        float scaleX = (float)frame.Width / _inputWidth;
        float scaleY = (float)frame.Height / _inputHeight;

        DecodeYolov8Output(output, scaleX, scaleY);

        if (_boxes.Count == 0)
            return [];

        CvDnn.NMSBoxes(_boxes, _confidences, _confidenceThreshold, _nmsThreshold, out int[] indices);

        var result = new List<Detection>(indices.Length);
        foreach (int idx in indices)
            result.Add(new Detection(_boxes[idx], ClassNames[_classIds[idx]], _confidences[idx]));

        return result;
    }

    /// <summary>
    /// Decodes YOLOv8 output [1, 4+numClasses, numDetections].
    /// No anchors, no objectness, no sigmoid — values are ready to use.
    /// </summary>
    private unsafe void DecodeYolov8Output(Mat output, float scaleX, float scaleY)
    {
        int channels = output.Size(1); // 6 = 4 bbox + 2 classes
        int numDetections = output.Size(2);
        int numClasses = channels - 4;

        float* data = (float*)output.DataPointer;

        for (int i = 0; i < numDetections; i++)
        {
            // Find best class score (no objectness in YOLOv8).
            float bestScore = 0f;
            int bestClassId = 0;
            for (int c = 0; c < numClasses; c++)
            {
                float score = data[(4 + c) * numDetections + i];
                if (score > bestScore)
                {
                    bestScore = score;
                    bestClassId = c;
                }
            }

            if (bestScore < _confidenceThreshold)
                continue;

            // Bbox: cx, cy, w, h in pixel coordinates relative to input size.
            float cx = data[0 * numDetections + i];
            float cy = data[1 * numDetections + i];
            float w = data[2 * numDetections + i];
            float h = data[3 * numDetections + i];

            int left = (int)((cx - w / 2) * scaleX);
            int top = (int)((cy - h / 2) * scaleY);

            _boxes.Add(new Rect(left, top, (int)(w * scaleX), (int)(h * scaleY)));
            _confidences.Add(bestScore);
            _classIds.Add(bestClassId);
        }
    }

    public void Dispose()
    {
        _net.Dispose();
    }
}
