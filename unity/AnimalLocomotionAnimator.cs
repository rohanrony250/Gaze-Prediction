using UnityEngine;
using UnityEngine.AI;

// Syncs the animal's animation to its NavMeshAgent movement.
//
// Preferred mode - generated controller: if the Animator has a float "Speed"
// parameter (controllers built via Tools > DGaze > Generate Clean Locomotion
// Controllers), we simply feed it the agent's speed and the controller's
// conditional transitions do the rest. Clean: nothing fights, no exit-time
// auto-cycling.
//
// Fallback mode - asset demo controller: the Animal Pack controllers have no
// parameters and auto-cycle through every clip (walk/idle/eat/die...) on
// exit-time transitions. Until they're replaced, we pin the animator to the
// movement-appropriate state each frame and cancel stray auto-transitions.
[RequireComponent(typeof(NavMeshAgent))]
[RequireComponent(typeof(Animator))]
public class AnimalLocomotionAnimator : MonoBehaviour
{
    [Header("Generated-controller mode (preferred)")]
    [Tooltip("Float parameter fed with the agent's speed (m/s). Auto-detected.")]
    public string speedParameter = "Speed";
    [Tooltip("Damping time (s) for Speed updates, smooths transitions.")]
    public float speedDamping = 0.15f;

    [Header("Fallback mode (asset demo controllers)")]
    [Tooltip("Animator state when stationary (exact name, e.g. 'idle' or 'idle A').")]
    public string idleStateName = "idle";
    [Tooltip("Animator state when moving.")]
    public string walkStateName = "walk";
    [Tooltip("Velocity (m/s) below which the animal is considered idle.")]
    public float idleVelocityThreshold = 0.1f;
    [Tooltip("Crossfade duration between states (seconds).")]
    public float crossfadeDuration = 0.2f;

    NavMeshAgent _agent;
    Animator _animator;
    bool _useSpeedParam;
    int _speedHash;

    void Awake()
    {
        _agent = GetComponent<NavMeshAgent>();
        _animator = GetComponent<Animator>();
        // NavMeshAgent owns the body position; clips must play in place.
        _animator.applyRootMotion = false;

        _speedHash = Animator.StringToHash(speedParameter);
        foreach (var p in _animator.parameters)
        {
            if (p.nameHash == _speedHash && p.type == AnimatorControllerParameterType.Float)
            {
                _useSpeedParam = true;
                break;
            }
        }
    }

    void Update()
    {
        float v = _agent.velocity.magnitude;

        if (_useSpeedParam)
        {
            _animator.SetFloat(_speedHash, v, speedDamping, Time.deltaTime);
            return;
        }

        // ---- fallback: pin the demo-reel controller to idle/walk ----
        bool hasActivePath = _agent.hasPath || _agent.pathPending;
        bool atDestination = !hasActivePath || _agent.remainingDistance <= _agent.stoppingDistance + 0.01f;
        string targetState = (atDestination && v < idleVelocityThreshold) ? idleStateName : walkStateName;

        if (_animator.IsInTransition(0))
        {
            // an exit-time auto-transition fired - if it isn't heading to our
            // target state, cancel it immediately
            if (!_animator.GetNextAnimatorStateInfo(0).IsName(targetState))
                _animator.Play(targetState);
        }
        else if (!_animator.GetCurrentAnimatorStateInfo(0).IsName(targetState))
        {
            _animator.CrossFadeInFixedTime(targetState, crossfadeDuration);
        }
    }
}
