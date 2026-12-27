# Changelog

## Unreleased

- New: `finetune.py` continues the training with your own labelled frames, and `train.py` trains from nothing. Both use the GPU with mixed precision.
- New architecture figures, drawn from the real data of one object, and one style for all figures.
- New test results: construction and demolition material, a second conveyor test, and picks with position errors.
- The collision and stacking removal is a separate step now: `propose` (model) and `remove_collisions` (geometry). `predict` gives the same grasps as before and also reports why an object has none.
- `Limits.samples` sets the number of grasps generated per object.
- Geometry (height map, raised areas, contact checks) runs on the GPU when there is one, with the same results; CPU otherwise.
- `predict` no longer generates grasps for objects below others, which saves time. `Limits(explain=True)` reports them again.
- New option `GraspPredictor(removal=...)`: `"model"` (new default) finds objects below others with a small network, `"geometry"` works as before, `None` switches the stacking and contact tests off. The model misses half as many of these objects.
- The collision and stacking removal moved to the package [Pick Filter](https://github.com/Evan-github-account/pick-filter), which is installed automatically. `GraspPredictor(removal=...)` works as before; it falls back to `"geometry"` with a warning if the stacking network cannot be loaded.
- New option `GraspPredictor(tool=...)` for other grippers. `Limits.top_only` is gone; use `removal=None`. The reason for a grasp that leans too far is now "lean" instead of "low score".
- About 20 % faster on a GPU: nothing is computed twice during the denoising steps and the checks. The grasps are the same up to rounding.
- Removed the scripts that drew the figures.
- Fixed: with the refinement switched off, the limit of grasps per object was ignored.
- New test result: 88.3 % successful picks with the movements of the simulated robot arm (`results/arm_movement_test.csv`).
- Installs Pick Filter 1.1.1. The results for the gripper are the same.

## 1.0.0

- First release: generator and discriminator weights, inference code, example scenes, evaluation data and figures.
