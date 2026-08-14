using UnityEngine;

public class BirdFlight : MonoBehaviour
{
    [Header("Flight Path")]
    [Tooltip("Horizontal radius (m) around the starting position for picking random flight targets.")]
    public float flightRadius = 30f;

    [Tooltip("Minimum height (m) above the bird's starting position.")]
    public float minHeight = 5f;

    [Tooltip("Maximum height (m) above the bird's starting position.")]
    public float maxHeight = 25f;

    [Tooltip("Flight speed (m/s).")]
    public float flightSpeed = 5f;

    [Tooltip("Seconds before picking a new random target.")]
    public float minWanderTime = 4f;
    public float maxWanderTime = 10f;

    [Tooltip("Distance to target at which a new target is picked.")]
    public float reachThreshold = 1.5f;

    [Header("Rotation")]
    [Tooltip("How quickly the bird turns toward its target direction.")]
    public float turnSpeed = 5f;

    [Header("Animation")]
    [Tooltip("Name of the flying state in the Animator. Check the bird's Animator Controller for the exact name (e.g. 'fly', 'Fly', 'Flying'). Leave empty to skip animation control.")]
    public string flyStateName = "fly";

    Vector3 _startPosition;
    Vector3 _targetPosition;
    float _wanderTimer;
    Animator _animator;

    void Start()
    {
        _startPosition = transform.position;
        _animator = GetComponent<Animator>();
        if (_animator != null && !string.IsNullOrEmpty(flyStateName))
        {
            _animator.CrossFadeInFixedTime(flyStateName, 0.2f);
        }
        PickNewTarget();
    }

    void Update()
    {
        _wanderTimer -= Time.deltaTime;
        if (_wanderTimer <= 0f || Vector3.Distance(transform.position, _targetPosition) < reachThreshold)
        {
            PickNewTarget();
        }

        Vector3 direction = _targetPosition - transform.position;
        if (direction.sqrMagnitude > 0.001f)
        {
            Quaternion targetRot = Quaternion.LookRotation(direction.normalized);
            transform.rotation = Quaternion.Slerp(transform.rotation, targetRot, turnSpeed * Time.deltaTime);
        }

        transform.position = Vector3.MoveTowards(transform.position, _targetPosition, flightSpeed * Time.deltaTime);
    }

    void PickNewTarget()
    {
        Vector2 randomCircle = Random.insideUnitCircle * flightRadius;
        float yOffset = Random.Range(minHeight, maxHeight);
        _targetPosition = new Vector3(
            _startPosition.x + randomCircle.x,
            _startPosition.y + yOffset,
            _startPosition.z + randomCircle.y
        );
        _wanderTimer = Random.Range(minWanderTime, maxWanderTime);
    }
}
