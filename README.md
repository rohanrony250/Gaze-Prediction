# Gaze Prediction for Adaptive Split Remote Rendering in VR

Code on whether short-horizon gaze prediction is accurate enough to shrink the
high-quality region a foveated split-rendering system must transmit.

A convolutional predictor is retrained under a **residual** objective (predicting the
*change* in gaze, so that persistence becomes the model's floor rather than its rival)
and evaluated under leave-one-participant-out cross-validation on 16 participants
recorded with an HTC VIVE Focus Vision.

## What is and is not here

This repository contains **code only**. It does not contain:

- **Participant data.** Gaze traces can carry information about identity and individual
  characteristics beyond the task being studied, and the consent obtained covered
  analysis, not publication. The dataset is not distributed.
- **DGaze.** The model backbone (`DGaze_ET_GazeHeadObject`) comes from Hu et al.'s
  released implementation, which is a prerequisite rather than vendored here.
- **Experiment logs and derived caches**, which are large and regenerable.

## Prerequisites

- Python 3.9+, PyTorch, NumPy, SciPy, OpenCV, matplotlib
- [DGaze](https://github.com/cranehzm/DGaze) (Hu et al., IEEE TVCG 2020), cloned locally
- DeepGaze IIE, for the saliency study only

Several scripts locate DGaze through a path constant near the top of the file. Point it
at your own clone before running them.

## Layout

| Directory | Contents |
|---|---|
| `dgaze_eval/` | Training, ablations, split-render simulator, and their tests |
| `reporting/` | Generates every table and figure from experiment logs |
| `unity/` | Headset-side C# components (see below) |

### Headset components

Written against Unity 6.3 with URP and the VIVE OpenXR plugin. Dropped into an
`Assets/Scripts/` folder; `BuildAnimalLocomotionControllers.cs` belongs in `Assets/Editor/`.

| Script | Role |
|---|---|
| `GazeDataLogger.cs` | 100 Hz logger, 32 synchronised channels of gaze, head pose, head velocity and nearby-object geometry |
| `TrackObjects.cs` | Maintains the three nearest dynamic objects in view and projects them to angular coordinates |
| `SaliencyCapture.cs` | Frame capture for the offline saliency stage |
| `EyeTrackerProbe.cs` | Standalone eye-tracker verification before anything was built on top of it |
| `AnimalIndicators.cs` | The in-world light-beam observation objective |
| `AnimalWander.cs`, `BirdFlight.cs` | NavMesh wandering for ground animals; waypoint flight for birds |
| `AnimalLocomotionAnimator.cs`, `BuildAnimalLocomotionControllers.cs` | Per-species animator controllers driven by a single speed parameter |
| `RunModifier.cs` | Held-button faster movement, part of the comfort configuration |
| `FpsDisplay.cs` | On-device frame-rate readout |

## Main entry points

```bash
# Headline accuracy: 16-fold leave-one-participant-out, 3 horizons, 48 trainings
python3 retrain_dgaze_v2.py --lopo

# Horizon mismatch: each trained model scored at every arrival time (no extra training)
python3 retrain_dgaze_v2.py --lopo --horizon-matrix

# Object-geometry ablation: capacity- and seed-matched, both arms in one sweep
python3 retrain_dgaze_v2.py --lopo --ablate-objects

# Region radius and bandwidth under the coverage policy
python3 split_render_sim.py --lopo

# Per-frame error distribution and percentiles
python3 error_distribution.py --lopo

# Session quality-control screening report
python3 qc_sessions.py
```

`retrain_dgaze_v2.py` excludes frame-enabled re-recordings by default, so folds stay
person-disjoint; pass `--include-rerecordings` to override.

## Script map

| Script | Produces |
|---|---|
| `retrain_dgaze_v2.py` | Headline accuracy; horizon-mismatch matrix; object-geometry ablation |
| `retrain_dgaze_v3_context.py` | Fixation-history and motion-onset ablations |
| `retrain_dgaze_v4_saliency.py` | Capacity-matched saliency ablation on this project's data |
| `saliency_ablation.py` | The same ablation on the reference dataset |
| `temporal_saliency_eval.py` | Saliency map-freshness analysis |
| `split_render_sim.py` | Region radius and bandwidth saving |
| `error_distribution.py` | Per-frame error distribution |
| `measure_inference.py` | Inference cost of the deployed predictor |
| `predictive_signal.py` | Correlation of candidate inputs with the gaze residual |
| `gaze_to_object.py` | How often gaze rests on a tracked object |
| `qc_sessions.py` | Per-session quality-control screening |
| `build_saliency.py` | DeepGaze IIE maps for frame-enabled sessions |
| `demo_foveation.py`, `saliency_video.py` | Qualitative foveation demonstrator |
| `baselines.py` | Persistence, ridge-linear and fixed-centre baselines |
| `retrain_dgaze.py`, `retrain_dgaze_finetune.py`, `offline_eval.py` | Earlier absolute-coordinate variants, retained because they are the evidence that the absolute formulation loses to persistence |

## Tests

The deterministic parts of the pipeline are covered; training itself is not, being
stochastic and expensive.

```bash
cd dgaze_eval && for t in test_*.py; do python3 "$t"; done
cd reporting  && for t in test_*.py; do python3 "$t"; done
```

`reporting/test_make_tables.py` asserts that figures recomputed from the raw experiment
logs match the values quoted in the dissertation, so a transcription error between an
experiment and the text fails a test rather than reaching print. Tests that depend on
logs or the dataset skip cleanly when those are absent.

## Acknowledgement

The model backbone derive from
**DGaze: CNN-Based Gaze Prediction in Dynamic Scenes**, Zhiming Hu, Sheng Li, Congyi
Zhang, Kangrui Yi, Guoping Wang and Dinesh Manocha, *IEEE Transactions on Visualization
and Computer Graphics*, 2020, used under the academic terms of its licence.
