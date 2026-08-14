using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;
using VIVE.OpenXR;
using VIVE.OpenXR.EyeTracker;

public class GazeDataLogger : MonoBehaviour
{
    [Header("References")]
    public Transform headTransform;
    public TrackObjects trackObjects;

    [Header("Session")]
    public string participantID = "P000";
    public bool autoStartOnPlay = true;

    [Header("Sampling")]
    [Tooltip("Target sample rate in Hz. Sets Time.fixedDeltaTime = 1/rate.")]
    public float sampleRateHz = 100f;

    [Tooltip("Skip eye-tracker API calls when running in the Unity Editor. Avoids XR_ERROR_SESSION_LOST log spam during pipeline testing without a headset.")]
    public bool skipEyeTrackerInEditor = true;

    [Header("Status (read-only)")]
    public bool isRecording;
    public string currentFilePath = "";
    public int rowsWritten;

    // Elapsed milliseconds since StartRecording, on the SAME clock as the CSV t_ms column.
    // Lets frame/saliency capture stamp each frame with a value that maps 1:1 onto a logged
    // row (so offline saliency can be aligned to the gaze/object data). -1 when not recording.
    public double RecordingElapsedMs =>
        isRecording ? (Time.realtimeSinceStartupAsDouble - _startTime) * 1000.0 : -1.0;

    StreamWriter _writer;
    double _startTime;
    float _prevHeadLon, _prevHeadLat;
    bool _prevHeadValid;
    // Max head angular speed (deg/s); matches DGaze's CalculateHeadVelocity.cs clamp.
    const float HeadVelClamp = 700f;
    readonly StringBuilder _sb = new StringBuilder(512);
    static readonly CultureInfo CI = CultureInfo.InvariantCulture;

    void Start()
    {
        Time.fixedDeltaTime = 1f / sampleRateHz;
        if (headTransform == null && Camera.main != null) headTransform = Camera.main.transform;
        if (trackObjects == null) trackObjects = FindObjectOfType<TrackObjects>();
        if (autoStartOnPlay) StartRecording();
    }

    void FixedUpdate()
    {
        if (!isRecording || _writer == null) return;
        WriteRow();
    }

    public void StartRecording()
    {
        if (isRecording) return;
        if (headTransform == null) { Debug.LogError("[GazeLogger] headTransform not set."); return; }

        string ts = System.DateTime.Now.ToString("yyyyMMdd_HHmmss");
        string filename = $"gaze_data_{ts}_{participantID}.csv";
        currentFilePath = Path.Combine(Application.persistentDataPath, filename);
        _writer = new StreamWriter(currentFilePath, false);
        _writer.WriteLine(
            "t_ms," +
            "head_pos_x,head_pos_y,head_pos_z," +
            "head_qx,head_qy,head_qz,head_qw," +
            "head_vyaw_dps,head_vpitch_dps," +
            "gaze_valid,gaze_yaw_deg,gaze_pitch_deg," +
            "gaze_fwd_x,gaze_fwd_y,gaze_fwd_z," +
            "left_openness,right_openness," +
            "left_pupil_mm,right_pupil_mm," +
            "obj1_name,obj1_angX,obj1_angY,obj1_dist," +
            "obj2_name,obj2_angX,obj2_angY,obj2_dist," +
            "obj3_name,obj3_angX,obj3_angY,obj3_dist"
        );
        _startTime = Time.realtimeSinceStartupAsDouble;
        _prevHeadValid = false;
        rowsWritten = 0;
        isRecording = true;
        Debug.Log($"[GazeLogger] START -> {currentFilePath}");
    }

    public void StopRecording()
    {
        if (!isRecording) return;
        isRecording = false;
        _writer?.Flush();
        _writer?.Close();
        _writer = null;
        Debug.Log($"[GazeLogger] STOP ({rowsWritten} rows) -> {currentFilePath}");
    }

    public void ToggleRecording()
    {
        if (isRecording) StopRecording(); else StartRecording();
    }

    void OnDestroy() { StopRecording(); }
    void OnApplicationQuit() { StopRecording(); }

    void WriteRow()
    {
        double tMs = (Time.realtimeSinceStartupAsDouble - _startTime) * 1000.0;

        Vector3 hpos = headTransform.position;
        Quaternion hrot = headTransform.rotation;
        Vector2 hv = ComputeHeadVelocity(hrot);

        bool gazeValid = false;
        Vector3 gazeFwd = Vector3.forward;
        float gazeYaw = 0f, gazePitch = 0f;
        float lOpen = -1f, rOpen = -1f, lPupil = -1f, rPupil = -1f;

        bool useEyeTracker = !(Application.isEditor && skipEyeTrackerInEditor);

        if (useEyeTracker && XR_HTC_eye_tracker.Interop.GetEyeGazeData(out XrSingleEyeGazeDataHTC[] gazes)
            && gazes != null && gazes.Length >= 2)
        {
            int li = (int)XrEyePositionHTC.XR_EYE_POSITION_LEFT_HTC;
            int ri = (int)XrEyePositionHTC.XR_EYE_POSITION_RIGHT_HTC;
            var L = gazes[li]; var R = gazes[ri];
            gazeValid = L.isValid && R.isValid;
            if (gazeValid)
            {
                // OpenXR eye-gaze poses are expressed in the XR *tracking* space
                // (the camera's parent / XR Origin frame), NOT world space.
                // headTransform.rotation is world, which already includes the rig's
                // own yaw. Mixing the two leaks any rig rotation into the recorded
                // gaze: Forest_DGaze's rig is yawed ~94 deg, which pushed recorded
                // gaze ~88 deg off head-center. Lift the gaze into WORLD space via
                // the camera's tracking-space parent first so both are in one frame.
                // (parent.rotation accumulates all rig ancestor rotations; with an
                // un-rotated rig this is identity and matches the old behaviour.)
                Vector3 lFwd = L.gazePose.orientation.ToUnityQuaternion() * Vector3.forward;
                Vector3 rFwd = R.gazePose.orientation.ToUnityQuaternion() * Vector3.forward;
                Vector3 gazeTracking = (lFwd + rFwd).normalized;
                gazeFwd = headTransform.parent != null
                    ? headTransform.parent.rotation * gazeTracking
                    : gazeTracking;
                Vector3 headLocalGaze = Quaternion.Inverse(headTransform.rotation) * gazeFwd;
                gazeYaw = Mathf.Atan2(headLocalGaze.x, headLocalGaze.z) * Mathf.Rad2Deg;
                gazePitch = Mathf.Atan2(headLocalGaze.y,
                    Mathf.Sqrt(headLocalGaze.x * headLocalGaze.x + headLocalGaze.z * headLocalGaze.z)) * Mathf.Rad2Deg;
            }
        }
        if (useEyeTracker && XR_HTC_eye_tracker.Interop.GetEyeGeometricData(out XrSingleEyeGeometricDataHTC[] geo)
            && geo != null && geo.Length >= 2)
        {
            lOpen = geo[0].eyeOpenness; rOpen = geo[1].eyeOpenness;
        }
        if (useEyeTracker && XR_HTC_eye_tracker.Interop.GetEyePupilData(out XrSingleEyePupilDataHTC[] pupils)
            && pupils != null && pupils.Length >= 2)
        {
            lPupil = pupils[0].pupilDiameter; rPupil = pupils[1].pupilDiameter;
        }

        List<TrackObjects.ObjectInfo> objs = trackObjects != null ? trackObjects.GetTrackedObjects() : null;

        _sb.Length = 0;
        _sb.Append(tMs.ToString("F2", CI)).Append(',');
        _sb.Append(hpos.x.ToString("F4", CI)).Append(',').Append(hpos.y.ToString("F4", CI)).Append(',').Append(hpos.z.ToString("F4", CI)).Append(',');
        _sb.Append(hrot.x.ToString("F4", CI)).Append(',').Append(hrot.y.ToString("F4", CI)).Append(',').Append(hrot.z.ToString("F4", CI)).Append(',').Append(hrot.w.ToString("F4", CI)).Append(',');
        _sb.Append(hv.x.ToString("F2", CI)).Append(',').Append(hv.y.ToString("F2", CI)).Append(',');
        _sb.Append(gazeValid ? 1 : 0).Append(',');
        _sb.Append(gazeYaw.ToString("F2", CI)).Append(',').Append(gazePitch.ToString("F2", CI)).Append(',');
        _sb.Append(gazeFwd.x.ToString("F4", CI)).Append(',').Append(gazeFwd.y.ToString("F4", CI)).Append(',').Append(gazeFwd.z.ToString("F4", CI)).Append(',');
        _sb.Append(lOpen.ToString("F2", CI)).Append(',').Append(rOpen.ToString("F2", CI)).Append(',');
        _sb.Append(lPupil.ToString("F2", CI)).Append(',').Append(rPupil.ToString("F2", CI)).Append(',');

        for (int i = 0; i < 3; i++)
        {
            if (objs != null && i < objs.Count && !string.IsNullOrEmpty(objs[i].objectName))
            {
                var o = objs[i];
                _sb.Append(SafeName(o.objectName)).Append(',');
                _sb.Append(o.position.x.ToString("F2", CI)).Append(',');
                _sb.Append(o.position.y.ToString("F2", CI)).Append(',');
                _sb.Append(o.distance.ToString("F2", CI));
            }
            else
            {
                _sb.Append("none,0,0,0");
            }
            if (i < 2) _sb.Append(',');
        }
        _writer.WriteLine(_sb.ToString());
        rowsWritten++;
    }

    // Head angular velocity (deg/s) as yaw (longitude) and pitch (latitude),
    // reproducing DGaze's original CalculateHeadVelocity.cs: derived from the
    // head FORWARD vector (gimbal-stable), NOT Unity Euler angles. Pitch is
    // positive when looking up. Uses the small-angle sin(delta) form and clamps
    // to +/-700 deg/s. (The previous Euler-based velocity was ~5x inflated and
    // had an inverted pitch sign vs the model DGaze was trained on.)
    Vector2 ComputeHeadVelocity(Quaternion currentRot)
    {
        Vector3 fwd = currentRot * Vector3.forward;
        float lon = Mathf.Atan2(fwd.x, fwd.z);
        float lat = Mathf.Atan2(fwd.y, Mathf.Sqrt(fwd.x * fwd.x + fwd.z * fwd.z));

        if (!_prevHeadValid)
        {
            _prevHeadLon = lon;
            _prevHeadLat = lat;
            _prevHeadValid = true;
            return Vector2.zero;
        }

        float dt = Mathf.Max(Time.fixedDeltaTime, 1e-4f);
        float vYaw = Mathf.Sin(lon - _prevHeadLon) * Mathf.Rad2Deg / dt;
        float vPitch = Mathf.Sin(lat - _prevHeadLat) * Mathf.Rad2Deg / dt;
        _prevHeadLon = lon;
        _prevHeadLat = lat;

        return new Vector2(Mathf.Clamp(vYaw, -HeadVelClamp, HeadVelClamp),
                           Mathf.Clamp(vPitch, -HeadVelClamp, HeadVelClamp));
    }

    static string SafeName(string n)
    {
        if (string.IsNullOrEmpty(n)) return "none";
        return n.Replace(',', '_').Replace('\n', '_').Replace('\r', '_');
    }
}
