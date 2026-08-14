using UnityEngine;
using UnityEngine.AI;

// Simple wandering behavior for animals in DGaze replication
// Attach this to each animal (horse, dog, cat, etc.)
public class AnimalWander : MonoBehaviour
{
    [Header("Wandering Settings")]
    public float wanderRadius = 15f;      // How far the animal can wander from start position
    public float minWanderTime = 3f;      // Minimum time before picking new destination
    public float maxWanderTime = 8f;      // Maximum time before picking new destination
    
    [Header("Movement Settings")]
    public float walkSpeed = 2f;          // Animal walking speed
    
    private NavMeshAgent agent;
    private float timer;
    private float currentWanderTime;
    private Vector3 startPosition;

    void Start()
    {
        agent = GetComponent<NavMeshAgent>();
        
        if (agent == null)
        {
            Debug.LogError("AnimalWander requires a NavMeshAgent component!");
            enabled = false;
            return;
        }
        
        // Set movement speed
        agent.speed = walkSpeed;
        
        // Remember starting position for wandering radius
        startPosition = transform.position;
        
        // Pick first wandering time
        currentWanderTime = Random.Range(minWanderTime, maxWanderTime);
        timer = 0;
        
        // Start wandering immediately
        PickNewDestination();
    }

    void Update()
    {
        timer += Time.deltaTime;

        // Time to pick a new destination?
        if (timer >= currentWanderTime)
        {
            PickNewDestination();
            timer = 0;
            currentWanderTime = Random.Range(minWanderTime, maxWanderTime);
        }
    }
    
    void PickNewDestination()
    {
        // Pick a random point within wanderRadius of start position
        Vector3 randomDirection = Random.insideUnitSphere * wanderRadius;
        randomDirection += startPosition;
        
        // Find nearest valid point on NavMesh
        NavMeshHit navHit;
        if (NavMesh.SamplePosition(randomDirection, out navHit, wanderRadius, NavMesh.AllAreas))
        {
            agent.SetDestination(navHit.position);
        }
        else
        {
            // If no valid position found, try again next frame
            timer = currentWanderTime;
        }
    }
    
    // Helper: Visualize wandering radius in editor
    void OnDrawGizmosSelected()
    {
        Vector3 center = Application.isPlaying ? startPosition : transform.position;
        Gizmos.color = Color.yellow;
        Gizmos.DrawWireSphere(center, wanderRadius);
    }
}
