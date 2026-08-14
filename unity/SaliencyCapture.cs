using System.Collections;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Experimental.Rendering;   // GraphicsFormat

// Captures the eye-camera's RGB view every 250 ms and saves it as a timestamped JPG, so that
// TRUE (bottom-up) saliency can be computed OFFLINE afterwards. This mirrors the DGaze authors'
// method: they screen-recorded each session and ran a saliency model over the frames later
// (see dgaze_eval/build_saliency.py for our offline stage).
//
// This REPLACES the old behaviour, which wrote a 24x24 GRAYSCALE luminance thumbnail. Luminance
// is not salience (a bright sky = high luminance / low salience; a small moving animal = the
// opposite), and a 24x24 gray thumbnail is far too degraded to run a saliency model on, so those
// captures were unusable. Here we keep the full-colour frame and defer saliency to the offline stage.
//
// Output: <persistentDataPath>/<csv-basename>_frames/frame_<idx>_<t_ms>.jpg, where t_ms is on the
// SAME clock as the CSV's t_ms column (logger.RecordingElapsedMs), so every frame maps onto a
// logged row. Uses AsyncGPUReadback (no render-thread stall, unlike the old ReadPixels) plus a
// background file write, to stay comfortable at 90 fps on the standalone headset.
public class SaliencyCapture : MonoBehaviour
{
    [Header("References")]
    public Camera sourceCamera;
    public GazeDataLogger logger;

    [Header("Capture")]
    [Tooltip("Saved RGB frame resolution (square). Saliency models want >=224; 256 is a good default.")]
    public int frameResolution = 256;
    [Tooltip("Capture interval in seconds. 100 ms (0.1) captures denser than DGaze's 250 ms so a faster saliency refresh can be studied offline; downsample to 0.25 to match DGaze exactly.")]
    public float captureInterval = 0.1f;
    [Tooltip("JPG quality (1-100). 90 keeps detail at ~15 KB/frame.")]
    [Range(1, 100)] public int jpgQuality = 90;
    [Tooltip("Flip rows so saved frames are upright. On the VIVE Focus Vision (URP SubmitRenderRequest) the readback is already top-down, so this must be OFF. Turn on only if frames come out upside down.")]
    public bool flipVertical = false;

    [Header("Status (read-only)")]
    public int framesRequested;
    public int framesWritten;
    public string sessionFolder = "";
    public string lastCapturePath = "";

    RenderTexture _rt;
    string _sessionFolder;
    string _lastCsvPath;
    Coroutine _loop;
    int _pending;                 // in-flight readback/encode/write chains
    const int MaxPending = 8;     // if the disk falls behind, skip a capture rather than pile up
    bool _warnedNoRender;         // one-shot guard for the "can't render this camera" error

    void OnEnable()
    {
        if (sourceCamera == null && Camera.main != null) sourceCamera = Camera.main;
        if (logger == null) logger = FindObjectOfType<GazeDataLogger>();
        _rt = new RenderTexture(frameResolution, frameResolution, 24, RenderTextureFormat.ARGB32);
        _loop = StartCoroutine(CaptureLoop());
    }

    void OnDisable()
    {
        if (_loop != null) StopCoroutine(_loop);
        AsyncGPUReadback.WaitAllRequests();   // let in-flight readbacks finish while _rt is still valid
        if (_rt != null) _rt.Release();
        _rt = null;
    }

    IEnumerator CaptureLoop()
    {
        var wait = new WaitForSecondsRealtime(captureInterval);
        while (true)
        {
            yield return wait;
            if (logger == null || !logger.isRecording || sourceCamera == null) continue;
            if (Volatile.Read(ref _pending) >= MaxPending) continue;   // disk can't keep up; drop this one
            CaptureOnce();
        }
    }

    void CaptureOnce()
    {
        // A new CSV path means a new recording => start a fresh frame folder and reset indices.
        if (logger.currentFilePath != _lastCsvPath)
        {
            _lastCsvPath = logger.currentFilePath;
            _sessionFolder = null;
            framesRequested = 0;
            framesWritten = 0;
        }
        if (_sessionFolder == null || !Directory.Exists(_sessionFolder))
        {
            // pair the folder to the CSV by name, e.g. gaze_data_..._P003.csv -> gaze_data_..._P003_frames/
            string baseName = string.IsNullOrEmpty(logger.currentFilePath)
                ? $"frames_{System.DateTime.Now:yyyyMMdd_HHmmss}_{logger.participantID}"
                : Path.GetFileNameWithoutExtension(logger.currentFilePath) + "_frames";
            _sessionFolder = Path.Combine(Application.persistentDataPath, baseName);
            Directory.CreateDirectory(_sessionFolder);
            sessionFolder = _sessionFolder;
        }

        // Render the eye camera into our offscreen RT. Under URP/HDRP, Camera.Render() is a no-op
        // ("not supported in Scriptable Render Pipelines") and would leave _rt stale/black, so use
        // the SRP render-request API (renders the XR camera in mono into _rt without disturbing the
        // headset view); fall back to Camera.Render() only on the built-in pipeline.
        var request = new RenderPipeline.StandardRequest { destination = _rt };
        if (RenderPipeline.SupportsRenderRequest(sourceCamera, request))
        {
            RenderPipeline.SubmitRenderRequest(sourceCamera, request);
        }
        else if (GraphicsSettings.currentRenderPipeline == null)
        {
            // Built-in pipeline: Camera.Render() is valid here.
            RenderTexture prevTarget = sourceCamera.targetTexture;
            sourceCamera.targetTexture = _rt;
            sourceCamera.Render();
            sourceCamera.targetTexture = prevTarget;
        }
        else
        {
            // An SRP is active but won't service a render request for this camera (often the XR
            // stereo camera). Camera.Render() would be a no-op here, so bail loudly rather than
            // silently saving black frames. Fix = point sourceCamera at a dedicated non-XR camera
            // that mirrors the eye pose.
            if (!_warnedNoRender)
            {
                Debug.LogError("[SaliencyCapture] The active render pipeline won't render this " +
                    "camera on request (XR stereo camera?). No frames will be captured. Assign a " +
                    "dedicated non-XR capture camera to 'Source Camera'.");
                _warnedNoRender = true;
            }
            return;
        }

        double tMs = logger.RecordingElapsedMs;   // stamp at render time, on the CSV clock
        int idx = framesRequested++;
        string folder = _sessionFolder;            // capture now; folder may roll over before the callback
        Interlocked.Increment(ref _pending);
        AsyncGPUReadback.Request(_rt, 0, TextureFormat.RGBA32,
            req => OnReadback(req, idx, tMs, folder));
    }

    void OnReadback(AsyncGPUReadbackRequest req, int idx, double tMs, string folder)
    {
        bool queuedWrite = false;
        try
        {
            if (req.hasError) { Debug.LogWarning("[SaliencyCapture] GPU readback error"); return; }
            byte[] data = req.GetData<byte>().ToArray();          // RGBA32, valid only in this callback -> copy out
            if (flipVertical) FlipVertical(data, frameResolution, frameResolution, 4);
            byte[] jpg = ImageConversion.EncodeArrayToJPG(
                data, GraphicsFormat.R8G8B8A8_UNorm,
                (uint)frameResolution, (uint)frameResolution, 0, jpgQuality);   // encode drops alpha
            string path = Path.Combine(folder, $"frame_{idx:D6}_{tMs:F0}.jpg");
            lastCapturePath = path;
            Task.Run(() =>                                         // disk write off the main thread
            {
                try { File.WriteAllBytes(path, jpg); Interlocked.Increment(ref framesWritten); }
                catch (System.Exception e) { Debug.LogWarning($"[SaliencyCapture] write failed: {e.Message}"); }
                finally { Interlocked.Decrement(ref _pending); }
            });
            queuedWrite = true;
        }
        catch (System.Exception e)
        {
            Debug.LogWarning($"[SaliencyCapture] encode failed: {e.Message}");
        }
        finally
        {
            if (!queuedWrite) Interlocked.Decrement(ref _pending);   // exactly one decrement per request
        }
    }

    // Swap rows top<->bottom so the saved JPG is upright (readback is bottom-up on GLES).
    static void FlipVertical(byte[] data, int width, int height, int bpp)
    {
        int stride = width * bpp;
        byte[] tmp = new byte[stride];
        for (int y = 0; y < height / 2; y++)
        {
            int top = y * stride, bot = (height - 1 - y) * stride;
            System.Array.Copy(data, top, tmp, 0, stride);
            System.Array.Copy(data, bot, data, top, stride);
            System.Array.Copy(tmp, 0, data, bot, stride);
        }
    }
}
