using UnityEngine;

// Lightweight frame-rate readout with three independent outputs:
//   - OnGUI label : shows in the Editor Game view / desktop spectator (default on).
//   - Headset HUD : a small world-space label pinned to the camera, visible in VR.
//   - Console log : prints FPS every `logInterval` s (read on device: `adb logcat -s Unity`).
// Drop on any GameObject in the scene.
//
// Research note: the headset HUD is on-screen, so it biases gaze and appears in saliency
// captures. Use the console log (or OnGUI on the spectator view) to monitor FPS during
// recorded sessions; keep the HUD for debugging only.
public class FpsDisplay : MonoBehaviour
{
    [Header("Outputs")]
    [Tooltip("Label in the Editor Game view / desktop spectator view.")]
    public bool onGuiLabel = true;
    [Tooltip("World-space label pinned to the camera (visible inside the headset).")]
    public bool headsetHud = false;
    [Tooltip("Print FPS to the log periodically (read with: adb logcat -s Unity).")]
    public bool logToConsole = false;
    public float logInterval = 2f;

    [Header("Settings")]
    [Tooltip("Target refresh rate; readout turns yellow below 95% and red below 80%.")]
    public float targetFps = 90f;
    [Tooltip("Smoothing window in seconds.")]
    public float smoothing = 0.5f;
    public Camera headCamera;

    float _fps, _ms, _logTimer;
    GUIStyle _style;
    TextMesh _hud;

    void Start()
    {
        if (headCamera == null && Camera.main != null) headCamera = Camera.main;
        if (headsetHud) CreateHud();
    }

    void Update()
    {
        float dt = Time.unscaledDeltaTime;
        if (dt > 0f)
        {
            float a = 1f - Mathf.Exp(-dt / Mathf.Max(0.0001f, smoothing));   // exp smoothing
            _ms = Mathf.Lerp(_ms, dt * 1000f, a);
            _fps = (_ms > 0f) ? 1000f / _ms : 0f;
        }

        if (logToConsole)
        {
            _logTimer += dt;
            if (_logTimer >= logInterval)
            {
                _logTimer = 0f;
                Debug.Log($"[FPS] {_fps:F0} fps ({_ms:F1} ms)");
            }
        }

        if (_hud != null)
        {
            _hud.text = $"{_fps:F0} FPS";
            _hud.color = FpsColor();
        }
    }

    Color FpsColor()
    {
        if (_fps >= targetFps * 0.95f) return Color.green;
        if (_fps >= targetFps * 0.80f) return Color.yellow;
        return Color.red;
    }

    void OnGUI()
    {
        if (!onGuiLabel) return;
        if (_style == null)
            _style = new GUIStyle(GUI.skin.label) { fontSize = 22, fontStyle = FontStyle.Bold };
        _style.normal.textColor = FpsColor();
        GUI.Label(new Rect(12, 8, 280, 30), $"{_fps:F0} FPS   ({_ms:F1} ms)", _style);
    }

    void CreateHud()
    {
        if (headCamera == null) return;
        var go = new GameObject("FPS_HUD");
        go.transform.SetParent(headCamera.transform, false);
        go.transform.localPosition = new Vector3(-0.18f, 0.16f, 0.6f);   // top-left, 0.6 m ahead
        go.transform.localRotation = Quaternion.identity;
        go.transform.localScale = Vector3.one * 0.012f;
        _hud = go.AddComponent<TextMesh>();
        _hud.text = "-- FPS";
        _hud.fontSize = 64;
        _hud.anchor = TextAnchor.UpperLeft;
        Font f = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");   // Unity 2022+/6
        if (f == null) f = Resources.GetBuiltinResource<Font>("Arial.ttf"); // older
        if (f != null)
        {
            _hud.font = f;
            go.GetComponent<MeshRenderer>().sharedMaterial = f.material;
        }
    }
}
