using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.Animations;
using UnityEditor.SceneManagement;
using UnityEngine;

// One-click replacement for the Animal Pack "demo reel" controllers.
//
// Those controllers have NO parameters and auto-cycle through every clip
// (walk -> idle -> run -> eat -> die) on exit-time transitions, which is why
// animals play "lie down" while the NavMeshAgent slides them around. This tool
// builds, for every animal in the open scene, a minimal controller that reuses
// the pack's own clips:
//   - wanderers: Idle <-> Walk (optional Run), driven by a float "Speed"
//                parameter, no exit times -> nothing fights the script.
//   - birds (BirdFlight): a single looping "fly" state.
// Generated assets go to Assets/Generated/LocomotionControllers/ and are
// assigned to the scene animals; the originals are left untouched, so you can
// always reassign them to revert.
//
// Usage: open Forest_DGaze, then  Tools > DGaze > Generate Clean Locomotion
// Controllers (Scene Animals). Then press Play.
public static class BuildAnimalLocomotionControllers
{
    const string OutDir = "Assets/Generated/LocomotionControllers";

    [MenuItem("Tools/DGaze/Generate Clean Locomotion Controllers (Scene Animals)")]
    public static void Generate()
    {
        var animators = Object.FindObjectsByType<Animator>(FindObjectsInactive.Include, FindObjectsSortMode.None);
        var cache = new Dictionary<AnimatorController, AnimatorController>();
        int built = 0, assigned = 0, skipped = 0;

        if (!Directory.Exists(OutDir))
        {
            Directory.CreateDirectory(OutDir);
            AssetDatabase.Refresh();
        }

        foreach (var anim in animators)
        {
            bool isWanderer = anim.GetComponent<AnimalWander>() != null
                              || anim.GetComponent<AnimalLocomotionAnimator>() != null;
            bool isBird = anim.GetComponent<BirdFlight>() != null;
            if (!isWanderer && !isBird) continue;

            var orig = anim.runtimeAnimatorController as AnimatorController;
            if (orig == null)
            {
                Debug.LogWarning($"[LocomotionGen] {anim.name}: no editable AnimatorController found - skipped.");
                skipped++;
                continue;
            }
            // already one of ours? nothing to do.
            if (AssetDatabase.GetAssetPath(orig).StartsWith(OutDir)) { skipped++; continue; }

            if (!cache.TryGetValue(orig, out var generated))
            {
                generated = isBird ? BuildBirdController(orig) : BuildWandererController(orig);
                if (generated != null) { cache[orig] = generated; built++; }
            }
            if (generated == null) { skipped++; continue; }

            Undo.RecordObject(anim, "Assign locomotion controller");
            anim.runtimeAnimatorController = generated;
            anim.applyRootMotion = false;   // NavMeshAgent/BirdFlight own the body position
            EditorUtility.SetDirty(anim);
            EditorSceneManager.MarkSceneDirty(anim.gameObject.scene);
            assigned++;
        }

        AssetDatabase.SaveAssets();
        Debug.Log($"[LocomotionGen] Done: {built} controller(s) built, {assigned} animal(s) assigned, {skipped} skipped. " +
                  $"Generated assets: {OutDir}. Originals untouched.");
    }

    // ---- builders ----------------------------------------------------------

    static AnimatorController BuildWandererController(AnimatorController orig)
    {
        AnimationClip idle = FindClip(orig, "idle");
        AnimationClip walk = FindClip(orig, "walk");
        AnimationClip run = FindClip(orig, "run");
        if (idle == null || walk == null)
        {
            Debug.LogWarning($"[LocomotionGen] {orig.name}: could not find both an 'idle' and a 'walk' clip - skipped. " +
                             "States found: " + StateNames(orig));
            return null;
        }

        var ctrl = CreateAt(orig, "_Locomotion");
        ctrl.AddParameter("Speed", AnimatorControllerParameterType.Float);
        var sm = ctrl.layers[0].stateMachine;

        var sIdle = sm.AddState("idle"); sIdle.motion = idle;
        var sWalk = sm.AddState("walk"); sWalk.motion = walk;
        sm.defaultState = sIdle;

        AddSpeedTransition(sIdle, sWalk, AnimatorConditionMode.Greater, 0.1f);
        AddSpeedTransition(sWalk, sIdle, AnimatorConditionMode.Less, 0.1f);

        if (run != null)
        {
            var sRun = sm.AddState("run"); sRun.motion = run;
            AddSpeedTransition(sWalk, sRun, AnimatorConditionMode.Greater, 3.0f);
            AddSpeedTransition(sRun, sWalk, AnimatorConditionMode.Less, 3.0f);
        }
        return ctrl;
    }

    static AnimatorController BuildBirdController(AnimatorController orig)
    {
        AnimationClip fly = FindClip(orig, "fly");
        if (fly == null)
        {
            Debug.LogWarning($"[LocomotionGen] {orig.name}: no 'fly' clip found - skipped. States: " + StateNames(orig));
            return null;
        }
        var ctrl = CreateAt(orig, "_Fly");
        var sm = ctrl.layers[0].stateMachine;
        var sFly = sm.AddState("fly"); sFly.motion = fly;
        sm.defaultState = sFly;     // single looping state, nothing else to cycle into
        return ctrl;
    }

    // ---- helpers ------------------------------------------------------------

    static AnimatorController CreateAt(AnimatorController orig, string suffix)
    {
        string name = Path.GetFileNameWithoutExtension(AssetDatabase.GetAssetPath(orig));
        string path = $"{OutDir}/{name}{suffix}.controller";
        if (AssetDatabase.LoadAssetAtPath<AnimatorController>(path) != null)
            AssetDatabase.DeleteAsset(path);   // regenerate idempotently
        return AnimatorController.CreateAnimatorControllerAtPath(path);
    }

    static void AddSpeedTransition(AnimatorState from, AnimatorState to, AnimatorConditionMode mode, float threshold)
    {
        var t = from.AddTransition(to);
        t.hasExitTime = false;                 // <- the whole point: no auto-cycling
        t.hasFixedDuration = true;
        t.duration = 0.2f;
        t.AddCondition(mode, threshold, "Speed");
    }

    static AnimationClip FindClip(AnimatorController ctrl, string keyword)
    {
        foreach (var st in ctrl.layers[0].stateMachine.states)
        {
            if (st.state.name.ToLowerInvariant().Contains(keyword) && st.state.motion is AnimationClip clip)
                return clip;
        }
        return null;
    }

    static string StateNames(AnimatorController ctrl)
    {
        var names = new List<string>();
        foreach (var st in ctrl.layers[0].stateMachine.states) names.Add(st.state.name);
        return string.Join(", ", names);
    }
}
