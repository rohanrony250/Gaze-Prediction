using UnityEngine;
using UnityEngine.AI;

// Wandering behaviour for the animals. Movement happens in continuous "bouts":
// the animal keeps a single gait (walk OR run) for a few seconds, retargeting a
// fresh point BEFORE it would brake at the current one, so the gait is sustained
// and smooth rather than the old short hop -> brake -> stop. At the end of a bout
// it eases to a natural stop (NavMeshAgent auto-braking) and may idle, then picks
// a new gait. Running only occurs if the animal's controller has a 'run' state.
public class AnimalWander : MonoBehaviour
{
    [Header("Wandering")]
    public float wanderRadius = 20f;          // how far it ranges from its start point

    [Header("Speeds")]
    public float walkSpeed = 2f;
    [Tooltip("Let the animal run, if its controller has a 'run' state. Auto-detected.")]
    public bool enableRunning = true;
    [Tooltip("Run speed (m/s). Must exceed the controller's walk->run threshold (3 m/s).")]
    public float runSpeed = 5f;
    [Range(0f, 1f)]
    [Tooltip("Chance a given bout is a run rather than a walk.")]
    public float runProbability = 0.35f;

    [Header("Pacing")]
    [Tooltip("Min/max length (s) of a continuous walk or run bout.")]
    public float minBoutTime = 4f;
    public float maxBoutTime = 9f;
    [Tooltip("Chance the animal idles at the end of a bout (otherwise it sets off again).")]
    [Range(0f, 1f)]
    public float pauseProbability = 0.5f;
    [Tooltip("Min/max idle pause length (s).")]
    public float minPauseTime = 2f;
    public float maxPauseTime = 5f;
    [Tooltip("Distance from the target at which a fresh point is chosen mid-bout. Keep above the agent's braking distance so the gait stays smooth.")]
    public float retargetDistance = 4f;

    NavMeshAgent agent;
    Animator animator;
    bool canRun;
    Vector3 startPosition;

    enum State { Moving, Idling }
    State state;
    float boutEndTime, idleEndTime;
    bool windingDown;

    void Start()
    {
        agent = GetComponent<NavMeshAgent>();
        if (agent == null)
        {
            Debug.LogError("AnimalWander requires a NavMeshAgent component!");
            enabled = false;
            return;
        }

        animator = GetComponent<Animator>();
        // Run only if a 'run' state exists (generated controllers add one when the
        // pack shipped a run clip); rabbits/etc. without one just walk.
        canRun = enableRunning && animator != null
                 && animator.HasState(0, Animator.StringToHash("run"));

        // auto-braking ON gives a smooth deceleration into the stop at a bout's end;
        // mid-bout we retarget before that braking starts, so motion stays continuous.
        agent.autoBraking = true;

        startPosition = transform.position;
        StartBout();
    }

    void Update()
    {
        if (state == State.Idling)
        {
            if (Time.time >= idleEndTime) StartBout();
            return;
        }

        // ---- Moving ----
        bool nearTarget = !agent.pathPending && agent.remainingDistance <= retargetDistance;

        if (!windingDown && Time.time >= boutEndTime)
        {
            // bout is over: aim at a near point ahead so the agent eases to a stop soon
            windingDown = true;
            Vector3 dir = agent.velocity.sqrMagnitude > 0.1f ? agent.velocity.normalized : transform.forward;
            Vector3 ahead = transform.position + dir * 3f;
            if (NavMesh.SamplePosition(ahead, out NavMeshHit h, 5f, NavMesh.AllAreas))
                agent.SetDestination(h.position);
        }

        if (!windingDown)
        {
            if (nearTarget) PickDestination();        // keep the gait flowing
        }
        else
        {
            bool stopped = !agent.pathPending
                           && agent.remainingDistance <= agent.stoppingDistance + 0.1f
                           && agent.velocity.sqrMagnitude < 0.05f;
            if (stopped)
            {
                windingDown = false;
                if (Random.value < pauseProbability) StartIdle();
                else StartBout();
            }
        }
    }

    void StartBout()
    {
        state = State.Moving;
        windingDown = false;
        agent.isStopped = false;
        bool running = canRun && Random.value < runProbability;
        agent.speed = running ? runSpeed : walkSpeed;
        boutEndTime = Time.time + Random.Range(minBoutTime, maxBoutTime);
        PickDestination();
    }

    void StartIdle()
    {
        state = State.Idling;
        idleEndTime = Time.time + Random.Range(minPauseTime, maxPauseTime);
    }

    void PickDestination()
    {
        Vector3 target = Random.insideUnitSphere * wanderRadius + startPosition;
        if (NavMesh.SamplePosition(target, out NavMeshHit navHit, wanderRadius, NavMesh.AllAreas))
            agent.SetDestination(navHit.position);
    }

    void OnDrawGizmosSelected()
    {
        Vector3 center = Application.isPlaying ? startPosition : transform.position;
        Gizmos.color = Color.yellow;
        Gizmos.DrawWireSphere(center, wanderRadius);
    }
}
