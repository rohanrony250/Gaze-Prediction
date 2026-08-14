using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.XR.Interaction.Toolkit.Locomotion.Movement;   // XRI 3.x ContinuousMoveProvider

// Hold a controller button to run: while the button is held the Continuous Move
// Provider's speed switches from walkSpeed to runSpeed, then back on release.
// Hold-to-run (not toggle) is deliberate - it keeps fast motion intermittent and
// participant-controlled, which is much gentler on VR comfort than constant speed.
//
// Attach to the XR Origin (VR) (it auto-finds the move provider in its children).
// Default run button = grip on either controller; rebind via Run Bindings.
//
// COMFORT: keep Run Speed modest (~3-4) and make sure the Tunneling Vignette is
// set up - fast smooth locomotion is the main cause of sim-sickness.
public class RunModifier : MonoBehaviour
{
    [Tooltip("Continuous Move Provider to modulate. Auto-found in children if left empty.")]
    public ContinuousMoveProvider moveProvider;

    [Tooltip("Normal walking speed (m/s).")]
    public float walkSpeed = 2f;
    [Tooltip("Speed while the run button is held (m/s). Keep modest for comfort - a jog, not a sprint.")]
    public float runSpeed = 3.5f;

    [Tooltip("Hold any of these to run. Default: grip on either controller. " +
             "Alternatives: .../primaryButton, .../primary2DAxisClick (thumbstick click).")]
    public string[] runBindings =
    {
        "<XRController>{LeftHand}/gripPressed",
        "<XRController>{RightHand}/gripPressed",
    };

    InputAction _run;

    void Awake()
    {
        if (moveProvider == null)
            moveProvider = GetComponentInChildren<ContinuousMoveProvider>();
        if (moveProvider == null)
        {
            Debug.LogError("[RunModifier] No ContinuousMoveProvider found.");
            enabled = false;
            return;
        }
        _run = new InputAction("Run", InputActionType.Button);
        foreach (var b in runBindings) _run.AddBinding(b);
    }

    void OnEnable() { _run?.Enable(); }
    void OnDisable() { _run?.Disable(); }

    void Update()
    {
        moveProvider.moveSpeed = (_run != null && _run.IsPressed()) ? runSpeed : walkSpeed;
    }
}
