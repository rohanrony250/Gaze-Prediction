using UnityEngine;
using VIVE.OpenXR;
using VIVE.OpenXR.EyeTracker;

public class EyeTrackerProbe : MonoBehaviour
{
    public float logInterval = 1.0f;
    public Transform gazeVisualizer;

    float _nextLogTime;
    int _validFrames;
    int _totalFrames;

    void Update()
    {
        _totalFrames++;

        bool ok = XR_HTC_eye_tracker.Interop.GetEyeGazeData(out XrSingleEyeGazeDataHTC[] gazes);
        if (!ok || gazes == null || gazes.Length < 2)
        {
            MaybeLog("[EyeProbe] No gaze data returned. Check: VIVE XR Eye Tracker enabled on Android tab, app deployed to headset, eye-tracking permission granted in Settings > Privacy.");
            return;
        }

        int li = (int)XrEyePositionHTC.XR_EYE_POSITION_LEFT_HTC;
        int ri = (int)XrEyePositionHTC.XR_EYE_POSITION_RIGHT_HTC;
        var L = gazes[li];
        var R = gazes[ri];
        bool bothValid = L.isValid && R.isValid;
        if (bothValid) _validFrames++;

        Vector3 lPos = L.gazePose.position.ToUnityVector();
        Vector3 rPos = R.gazePose.position.ToUnityVector();
        Vector3 lFwd = L.gazePose.orientation.ToUnityQuaternion() * Vector3.forward;
        Vector3 rFwd = R.gazePose.orientation.ToUnityQuaternion() * Vector3.forward;
        Vector3 origin = (lPos + rPos) * 0.5f;
        Vector3 fwd = (lFwd + rFwd).normalized;

        XR_HTC_eye_tracker.Interop.GetEyePupilData(out XrSingleEyePupilDataHTC[] pupils);
        XR_HTC_eye_tracker.Interop.GetEyeGeometricData(out XrSingleEyeGeometricDataHTC[] geo);

        float lOpen = (geo != null && geo.Length >= 2) ? geo[li].eyeOpenness : -1f;
        float rOpen = (geo != null && geo.Length >= 2) ? geo[ri].eyeOpenness : -1f;
        float lPupil = (pupils != null && pupils.Length >= 2) ? pupils[li].pupilDiameter : -1f;
        float rPupil = (pupils != null && pupils.Length >= 2) ? pupils[ri].pupilDiameter : -1f;

        if (gazeVisualizer != null && bothValid)
        {
            gazeVisualizer.position = transform.position + origin;
            gazeVisualizer.rotation = Quaternion.LookRotation(fwd, Vector3.up);
        }

        MaybeLog(
            $"[EyeProbe] valid=(L:{L.isValid} R:{R.isValid})  " +
            $"fwd=({fwd.x:F3},{fwd.y:F3},{fwd.z:F3})  " +
            $"origin=({origin.x:F3},{origin.y:F3},{origin.z:F3})  " +
            $"openness L={lOpen:F2} R={rOpen:F2}  " +
            $"pupil_mm L={lPupil:F2} R={rPupil:F2}  " +
            $"validRate={_validFrames}/{_totalFrames} ({(100f*_validFrames/Mathf.Max(1,_totalFrames)):F0}%)"
        );
    }

    void MaybeLog(string msg)
    {
        if (Time.unscaledTime < _nextLogTime) return;
        _nextLogTime = Time.unscaledTime + logInterval;
        Debug.Log(msg);
    }
}
