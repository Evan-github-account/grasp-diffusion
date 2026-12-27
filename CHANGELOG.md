# Changelog

## 1.1.0

- **New weights.** Both networks also learned from about 500,000 simulated picks in which the arm carries the object away. 94.9 % instead of 88.3 % successful picks in 600 new simulated piles. On a moving conveyor the success rate is the same as before (94 %).
- The score is now an estimate of the probability that a grasp holds. Values are higher than those of 1.0.0: adjust your own thresholds.
- The training includes construction and demolition material, further cans and bottles, and random shapes: 61 instead of 34 kinds of objects.
- The discriminator is larger (1.68 M instead of 0.49 M parameters). Weights of 1.0.0 can still be loaded.
- New: `finetune.py` continues the training with your own labelled frames, and `train.py` trains from nothing. Both use the GPU with mixed precision.
- New architecture figures, drawn from the real data of one object, and one style for all figures.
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
- Results that only describe the weights of 1.0.0 were removed, or are marked as such.
- Installs Pick Filter 1.1.1. The results for the gripper are the same.

## 1.0.0

- First release: generator and discriminator weights, inference code, example scenes, evaluation data and figures.
