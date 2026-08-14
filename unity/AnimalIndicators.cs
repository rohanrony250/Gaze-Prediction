using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

// Spawns a soft glowing sky-beam (+ optional base-glow disc) above every dynamic
// animal so a participant can locate them. The beam is a transparent shaft that
// fades out toward the top and feathers at the edges (generated gradient texture,
// no assets). Two objective modes:
//
//   Observe objective (default): look at an animal (within Observe Angle of the
//   view centre AND within Observe Max Distance) for Observe Time seconds; it
//   checks off, the beam pops once and switches off PERMANENTLY. Progress is
//   logged for the experimenter ("[Observe] checked off X (3/8)").
//
//   Grouped observe: animals whose name matches Group By Name Contains (default
//   the birds) share ONE objective - looking at any one of them for Observe Time
//   clears the whole group, since birds are naturally glanced at / pursued rather
//   than fixated on for seconds. Logging is unaffected (still per-object).
//
//   Reach mode (Observe Objective off): the beam hides within Reach Distance and
//   reappears when the user leaves.
//
// Feedback is diegetic (the in-world beam); the checklist is logged, not drawn in
// the headset, so it never biases the participant's gaze.
public class AnimalIndicators : MonoBehaviour
{
    [Header("References")]
    public Camera eyeCamera;

    [Header("Appearance")]
    public Color markerColor = new Color(1f, 0.85f, 0.15f, 1f);
    public float heightAboveAnimal = 0.6f;
    public float baseSize = 0.35f;
    public bool scaleWithDistance = true;
    public float distanceScale = 0.04f;
    public bool renderThroughOcclusion = true;
    public bool pulse = true;
    public float pulseSpeed = 3f;
    public float pulseAmount = 0.15f;

    [Header("Sky beacon")]
    public bool skyBeacon = true;
    public float beaconHeight = 50f;
    public float beaconWidth = 0.5f;

    [Header("Beam style")]
    [Tooltip("Soft glowing disc where the beam meets the ground.")]
    public bool baseGlow = true;
    [Tooltip("Radius (m) of the base glow disc.")]
    public float baseGlowRadius = 1.5f;
    [Tooltip("Additive blending (ethereal glow) instead of a soft transparent fade. Can wash out on a bright sky.")]
    public bool additiveGlow = false;

    [Header("Observe objective (gaze-dwell checklist)")]
    public bool observeObjective = true;
    public float observeAngle = 12f;
    public float observeMaxDistance = 20f;
    public float observeTime = 10f;
    public float completionFlashTime = 0.6f;

    [Tooltip("Animals whose name contains any of these tokens (case-insensitive) share ONE observe " +
             "objective: looking at any of them for Observe Time clears the whole group's beams at once. " +
             "Everything else is observed individually. Default groups the birds (Tucano), which are " +
             "naturally glanced at / pursued rather than fixated on for seconds. Leave empty to disable.")]
    public string[] groupByNameContains = { "tucano" };

    [Header("Reach mode (used only when Observe Objective is OFF)")]
    public bool hideWhenReached = true;
    public float reachDistance = 30f;
    public float reachHysteresis = 5f;
    public bool latchWhenReached = false;

    [Header("Runtime")]
    public bool showMarkers = true;

    [Header("Status (read-only)")]
    public int observedCount;
    public int reachedCount;

    readonly List<Transform> _animals = new List<Transform>();
    readonly List<Transform> _markers = new List<Transform>();
    readonly List<Transform> _baseGlows = new List<Transform>();
    readonly List<string> _names = new List<string>();
    readonly List<bool> _reached = new List<bool>();
    readonly List<float> _dwell = new List<float>();
    readonly List<bool> _observed = new List<bool>();
    readonly List<float> _flashUntil = new List<float>();
    readonly List<int> _groupIdx = new List<int>();         // per animal: -1 standalone, else index into _groupKeys
    readonly List<string> _groupKeys = new List<string>();  // distinct group tokens encountered (e.g. "tucano")
    float[] _groupDwell;                                    // shared cumulative look-time, per group
    bool[] _groupDone;                                      // group already checked off
    bool[] _groupLooked;                                    // any member looked at this frame (reused buffer)
    Transform _container;

    void Start()
    {
        if (eyeCamera == null && Camera.main != null) eyeCamera = Camera.main;

        Material beamMat = MakeTransparentMaterial(BeamTexture());
        Material glowMat = MakeTransparentMaterial(RadialTexture());
        _container = new GameObject("AnimalIndicators_Markers").transform;

        foreach (Transform child in transform)
        {
            _animals.Add(child);
            _names.Add(child.name);
            _markers.Add(MakeQuad("Beam_" + child.name, beamMat));
            _baseGlows.Add(baseGlow ? MakeQuad("Glow_" + child.name, glowMat) : null);
            _reached.Add(false);
            _dwell.Add(0f);
            _observed.Add(false);
            _flashUntil.Add(0f);

            // group assignment: animals matching groupByNameContains (default birds) share one objective
            string key = GroupKeyFor(child.name);
            int gi = -1;
            if (key.Length > 0)
            {
                gi = _groupKeys.IndexOf(key);
                if (gi < 0) { _groupKeys.Add(key); gi = _groupKeys.Count - 1; }
            }
            _groupIdx.Add(gi);
        }
        _groupDwell = new float[_groupKeys.Count];
        _groupDone = new bool[_groupKeys.Count];
        _groupLooked = new bool[_groupKeys.Count];
    }

    // Returns the group token an animal belongs to ("" = standalone / observed individually).
    string GroupKeyFor(string name)
    {
        if (groupByNameContains == null || name == null) return "";
        string lower = name.ToLowerInvariant();
        foreach (var tok in groupByNameContains)
            if (!string.IsNullOrEmpty(tok) && lower.Contains(tok.ToLowerInvariant()))
                return tok.ToLowerInvariant();
        return "";
    }

    // Marks one animal observed (beam pops then latches off). silent=true suppresses the
    // per-animal log line - used by group check-off, which logs once for the whole group.
    void CheckOff(int i, bool silent = false)
    {
        _observed[i] = true;
        _flashUntil[i] = Time.time + completionFlashTime;
        observedCount++;
        if (!silent)
            Debug.Log($"[Observe] checked off {_names[i]}  ({observedCount}/{_animals.Count})"
                      + (observedCount >= _animals.Count ? "   -- ALL OBSERVED" : ""));
    }

    Transform MakeQuad(string name, Material m)
    {
        GameObject q = GameObject.CreatePrimitive(PrimitiveType.Quad);
        q.name = name;
        var col = q.GetComponent<Collider>();
        if (col != null) Destroy(col);
        q.GetComponent<Renderer>().sharedMaterial = m;
        q.transform.SetParent(_container, true);
        return q.transform;
    }

    void LateUpdate()
    {
        if (eyeCamera == null) return;
        Vector3 camPos = eyeCamera.transform.position;
        Vector3 camFwd = eyeCamera.transform.forward;
        int reached = 0;

        if (observeObjective && _groupLooked != null)
            System.Array.Clear(_groupLooked, 0, _groupLooked.Length);

        for (int i = 0; i < _animals.Count; i++)
        {
            Transform a = _animals[i], mk = _markers[i], glow = _baseGlows[i];
            if (a == null || mk == null) continue;
            if (!a.gameObject.activeInHierarchy)
            {
                if (mk.gameObject.activeSelf) mk.gameObject.SetActive(false);
                if (glow != null && glow.gameObject.activeSelf) glow.gameObject.SetActive(false);
                continue;
            }

            Renderer rend = a.GetComponentInChildren<Renderer>();
            Vector3 center = rend != null ? rend.bounds.center : a.position;
            float camDist = Vector3.Distance(center, camPos);

            bool hidden;
            float popMul = 1f;

            if (observeObjective)
            {
                if (!_observed[i])
                {
                    float ang = Vector3.Angle(camFwd, center - camPos);
                    if (ang <= observeAngle && camDist <= observeMaxDistance)
                    {
                        int gi = _groupIdx[i];
                        if (gi < 0)                          // standalone animal: its own dwell timer
                        {
                            _dwell[i] += Time.deltaTime;
                            if (_dwell[i] >= observeTime) CheckOff(i);
                        }
                        else                                 // grouped (birds): shared dwell, settled after the loop
                        {
                            _groupLooked[gi] = true;
                        }
                    }
                }
                bool flashing = _observed[i] && Time.time < _flashUntil[i];
                if (flashing)
                {
                    float p = (_flashUntil[i] - Time.time) / Mathf.Max(0.01f, completionFlashTime);
                    popMul = 1f + 2f * p;
                }
                hidden = _observed[i] && !flashing;
            }
            else
            {
                bool wasHidden = _reached[i];
                if (!hideWhenReached) hidden = false;
                else if (latchWhenReached) hidden = wasHidden || camDist <= reachDistance;
                else hidden = wasHidden ? camDist <= reachDistance + reachHysteresis
                                        : camDist <= reachDistance;
                _reached[i] = hidden;
                if (hidden) reached++;
            }

            bool on = showMarkers && !hidden;
            if (mk.gameObject.activeSelf != on) mk.gameObject.SetActive(on);
            if (glow != null && glow.gameObject.activeSelf != on) glow.gameObject.SetActive(on);
            if (!on) continue;

            Vector3 top = rend != null
                ? new Vector3(center.x, rend.bounds.max.y, center.z)
                : a.position;
            float distScale = scaleWithDistance ? Mathf.Max(1f, camDist * distanceScale) : 1f;
            float pulseScale = pulse ? 1f + pulseAmount * Mathf.Sin(Time.time * pulseSpeed) : 1f;

            if (skyBeacon)
            {
                mk.position = top + Vector3.up * (beaconHeight * 0.5f);
                Vector3 toCam = camPos - mk.position; toCam.y = 0f;
                if (toCam.sqrMagnitude > 1e-4f)
                    mk.rotation = Quaternion.LookRotation(toCam.normalized, Vector3.up);
                mk.localScale = new Vector3(beaconWidth * distScale * pulseScale * popMul, beaconHeight, 1f);
            }
            else
            {
                mk.position = top + Vector3.up * heightAboveAnimal;
                mk.rotation = eyeCamera.transform.rotation;
                float s = baseSize * distScale * pulseScale * popMul;
                mk.localScale = new Vector3(s, s, s);
            }

            if (glow != null)
            {
                Vector3 foot = rend != null ? new Vector3(center.x, rend.bounds.min.y + 0.05f, center.z) : a.position;
                glow.position = foot;
                glow.rotation = Quaternion.Euler(90f, 0f, 0f);   // lie flat on the ground
                float g = baseGlowRadius * 2f * pulseScale;
                glow.localScale = new Vector3(g, g, 1f);
            }
        }

        // grouped observe: accumulate each group's shared dwell once per frame, and when it
        // reaches Observe Time, check off every member together (all beams pop then hide).
        if (observeObjective)
            for (int gi = 0; gi < _groupKeys.Count; gi++)
            {
                if (_groupDone[gi] || !_groupLooked[gi]) continue;
                _groupDwell[gi] += Time.deltaTime;
                if (_groupDwell[gi] < observeTime) continue;
                _groupDone[gi] = true;
                int members = 0;
                for (int i = 0; i < _animals.Count; i++)
                    if (_groupIdx[i] == gi && !_observed[i]) { CheckOff(i, true); members++; }
                Debug.Log($"[Observe] checked off the '{_groupKeys[gi]}' group ({members} together)  "
                          + $"({observedCount}/{_animals.Count})"
                          + (observedCount >= _animals.Count ? "   -- ALL OBSERVED" : ""));
            }

        if (!observeObjective) reachedCount = reached;
    }

    // ---- material / texture generation (runtime, no assets) -----------------

    Material MakeTransparentMaterial(Texture2D tex)
    {
        Shader sh = Shader.Find("Universal Render Pipeline/Unlit");
        if (sh == null) sh = Shader.Find("Sprites/Default");
        var m = new Material(sh);
        if (m.HasProperty("_BaseMap")) m.SetTexture("_BaseMap", tex);
        if (m.HasProperty("_MainTex")) m.SetTexture("_MainTex", tex);
        if (m.HasProperty("_BaseColor")) m.SetColor("_BaseColor", markerColor);
        if (m.HasProperty("_Color")) m.SetColor("_Color", markerColor);
        if (m.HasProperty("_Cull")) m.SetFloat("_Cull", (float)CullMode.Off);

        // transparent blend (alpha fade, or soft-additive glow)
        m.SetOverrideTag("RenderType", "Transparent");
        if (m.HasProperty("_Surface")) m.SetFloat("_Surface", 1f);
        m.EnableKeyword("_SURFACE_TYPE_TRANSPARENT");
        int src = (int)BlendMode.SrcAlpha;
        int dst = additiveGlow ? (int)BlendMode.One : (int)BlendMode.OneMinusSrcAlpha;
        if (m.HasProperty("_SrcBlend")) m.SetFloat("_SrcBlend", src);
        if (m.HasProperty("_DstBlend")) m.SetFloat("_DstBlend", dst);
        if (m.HasProperty("_ZWrite")) m.SetFloat("_ZWrite", 0f);
        m.renderQueue = renderThroughOcclusion ? 5000 : (int)RenderQueue.Transparent;
        if (renderThroughOcclusion && m.HasProperty("_ZTest"))
            m.SetFloat("_ZTest", (float)CompareFunction.Always);
        return m;
    }

    // vertical shaft: opaque at the base, fading to nothing at the top (#1),
    // with soft feathered side edges (#2). RGB white (tinted by _BaseColor).
    Texture2D BeamTexture()
    {
        const int W = 32, H = 128;
        var tex = new Texture2D(W, H, TextureFormat.RGBA32, false) { wrapMode = TextureWrapMode.Clamp };
        var px = new Color[W * H];
        for (int y = 0; y < H; y++)
        {
            float v = y / (float)(H - 1);                      // 0 base -> 1 top
            float vFade = Mathf.Pow(Mathf.Clamp01(1f - v), 1.4f);
            for (int x = 0; x < W; x++)
            {
                float u = x / (float)(W - 1);
                float h = Mathf.SmoothStep(0f, 1f, Mathf.Clamp01(1f - Mathf.Abs(u - 0.5f) * 2f));
                px[y * W + x] = new Color(1f, 1f, 1f, vFade * h);
            }
        }
        tex.SetPixels(px); tex.Apply();
        return tex;
    }

    // soft radial disc for the base glow (#4): bright centre fading to the edge.
    Texture2D RadialTexture()
    {
        const int S = 64;
        var tex = new Texture2D(S, S, TextureFormat.RGBA32, false) { wrapMode = TextureWrapMode.Clamp };
        var px = new Color[S * S];
        for (int y = 0; y < S; y++)
            for (int x = 0; x < S; x++)
            {
                float dx = (x / (float)(S - 1) - 0.5f) * 2f, dy = (y / (float)(S - 1) - 0.5f) * 2f;
                float a = Mathf.SmoothStep(0f, 1f, Mathf.Clamp01(1f - Mathf.Sqrt(dx * dx + dy * dy)));
                px[y * S + x] = new Color(1f, 1f, 1f, a);
            }
        tex.SetPixels(px); tex.Apply();
        return tex;
    }

    public void ResetObjective()
    {
        for (int i = 0; i < _animals.Count; i++)
        {
            _reached[i] = false;
            _dwell[i] = 0f;
            _observed[i] = false;
            _flashUntil[i] = 0f;
        }
        if (_groupDwell != null) System.Array.Clear(_groupDwell, 0, _groupDwell.Length);
        if (_groupDone != null) System.Array.Clear(_groupDone, 0, _groupDone.Length);
        observedCount = 0;
        reachedCount = 0;
    }
}
