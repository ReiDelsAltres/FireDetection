using FireDetection;
using OpenCvSharp;

const string modelPath = @"C:\Projects\VisualStudio\FireDetection\runs\fire\weights\best.onnx";
const string videoFile = "457811_Fire_Grass_Fire_3840x2160.mp4";

if (!File.Exists(modelPath))
{
    Console.Error.WriteLine($"Model file not found: {Path.GetFullPath(modelPath)}");
    return;
}

using var detector = new YoloFireDetector(modelPath);
using var capture = new VideoCapture(videoFile);

if (!capture.IsOpened())
{
    Console.Error.WriteLine($"Cannot open video: {videoFile}");
    return;
}

double fps = capture.Get(VideoCaptureProperties.Fps);
int frameDelay = fps > 0 ? (int)(1000.0 / fps) : 1;

Console.WriteLine($"Playing {videoFile} ({fps:F1} FPS). Press ESC to exit.");

const string windowName = "Fire Detection";
Cv2.NamedWindow(windowName, WindowFlags.Normal);
Cv2.ResizeWindow(windowName, 1600, 900);

using var frame = new Mat();
using var detectionFrame = new Mat();

// Background detection with Monitor-based state machine.
// States: Idle → FrameReady → Running → Idle ...
object sync = new();
bool frameSubmitted = false;
bool detectionBusy = false;
bool running = true;
List<Detection> lastResults = [];

var detectionTask = Task.Factory.StartNew(() =>
{
    while (true)
    {
        lock (sync)
        {
            detectionBusy = false;
            while (!frameSubmitted)
            {
                if (!running) return;
                Monitor.Wait(sync);
            }
            frameSubmitted = false;
            detectionBusy = true;
        }

        var results = detector.Detect(detectionFrame);
        Volatile.Write(ref lastResults, results);
    }
}, TaskCreationOptions.LongRunning);

while (true)
{
    if (!capture.Read(frame) || frame.Empty())
    {
        Console.WriteLine("Video ended.");
        break;
    }

    // Submit frame to detection thread only when it's idle.
    // CopyTo happens under lock so detectionFrame is never written
    // while the detection thread is reading it.
    lock (sync)
    {
        if (!detectionBusy)
        {
            frame.CopyTo(detectionFrame);
            frameSubmitted = true;
            Monitor.Pulse(sync);
        }
    }

    var detections = Volatile.Read(ref lastResults);

    if (detections.Count > 0)
    {
        Console.WriteLine($"WARNING — {detections.Count} detection(s)");

        foreach (var det in detections)
        {
            var color = det.Label == "fire" ? Scalar.Red : Scalar.Yellow;
            Cv2.Rectangle(frame, det.Box, color, 3);
            Cv2.PutText(
                frame,
                $"{det.Label.ToUpper()} {det.Confidence:P0}",
                new Point(det.Box.X, det.Box.Y - 10),
                HersheyFonts.HersheySimplex,
                0.9,
                color,
                2);
        }
    }

    Cv2.ImShow(windowName, frame);

    if (Cv2.WaitKey(frameDelay) == 27) // ESC
        break;
}

lock (sync)
{
    running = false;
    Monitor.Pulse(sync);
}
detectionTask.Wait();

Cv2.DestroyAllWindows();
