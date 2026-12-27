# Model card: Grasp Diffusion 1.1.0

| | |
|---|---|
| Task | Grasps for an angular two-jaw gripper from one depth image |
| Gripper | Angular (trained and tested in simulation); parallel only after adaptation, not tested |
| Networks | Diffusion transformer (2.96 M parameters), CNN discriminator (1.68 M parameters) |
| File | `weights/grasp_diffusion.pt`, 18.6 MB |
| SHA-256 | `036a3a7ac7b9b9dd2ad09779239cfa2447ef24f19f1519cbf49eb9bab9d8f0bd` |
| Stacking network | in the package [Pick Filter](https://github.com/Evan-github-account/pick-filter), 0.12 M parameters; finds objects below others |
| Licence | Apache-2.0 |

## Intended use

Research, teaching and development of robotic picking from cluttered scenes, with a camera looking down on a flat surface. Commercial use is allowed.

The model is not a safety function. Do not use it as the only protection for people or equipment, and do not use it to grasp people or animals.

## Training data

- **Labelled scenes:** 2,992 scenes with 87,870 object views, rendered and labelled by a geometric rule in a physics simulator.
- **Picks tried out:** 5,000 simulated piles, in which about 72,000 grasps were tried five times each and another 144,000 once, with random position errors and recorded movements of a robot arm.

The objects are 49 kinds of packaging and household items, 12 kinds of construction and demolition material and random shapes, all with random size, bends, twists and dents; the [README](README.md#training-objects) lists them. The data contains no real images and no personal data. It is not part of this repository.

## Training

The networks were trained in stages. The last one, which uses the outcome of the picks:

| | Generator | Discriminator |
|---|---|---|
| Steps | 8,000 | 8,000 |
| Optimiser | AdamW, one-cycle schedule, peak rate 2e-4 | AdamW, one-cycle schedule, peak rate 6e-4 |
| Learns from | grasps that held every time (30 %), its own grasps with a high score (40 %), geometric labels (30 %) | how often each grasp held |
| Loss | Smooth L1 on the clean grasp, weighted by noise level | Binary cross-entropy |
| Augmentation | Rotation, mirroring, point and height noise | Mirroring, height noise |

Before that, both had been trained with the geometric labels, the generator for 30,000 steps on 1,596 of the scenes and then for 8,000 steps with further ones, the discriminator for 12,000 steps. The scores were adjusted to the success rate in 500 piles kept out of the training. The last stage took about one hour on a laptop GPU (RTX 3050 Ti, 4 GB), without the simulation of the picks.

## Evaluation

Successful picks in simulation. Run `python scripts/evaluate.py` to recompute the numbers from `results/`.

| Every object of 600 new piles, position errors, movements of the arm | Household objects | Construction material | Unusual shapes | All |
|---|---|---|---|---|
| **1.1.0,** `removal="geometry"`, no refinement | 96.9 % | 93.6 % | 94.3 % | **94.9 % of 3,880** |
| **1.1.0,** default settings | 95.7 % | 93.5 % | 94.4 % | **94.6 % of 3,776** |
| 1.0.0, `removal="geometry"`, no refinement | 88.5 % | 88.5 % | 88.0 % | 88.3 % of 4,016 |

The unusual shapes were never used in training. The mean squared error of the score (Brier score) fell from 0.31 to 0.04.

On a moving conveyor with a simulated robot arm, 1.1.0 delivered 468 of 499 picks (94 %) and 1.0.0 420 of 448 (94 %). These 28 runs were also meant for tuning. A final conveyor test of 1.1.0 has not been made; that of 1.0.0 gave 92 of 96 and 210 of 228.

Objects below others, 300 new simulated piles: the stacking network finds 420 of 502 with 156 false alarms among 2,621 other objects; the geometric method finds 334 with 172 false alarms. The picking tests in the README were made with the geometric method.

## Limitations

- Not tested on a real robot or with real depth images.
- The better success rate was measured on piles at rest; on the moving conveyor it has not been confirmed.
- The score is a probability only in the simulation it was learned from.
- Valid for one gripper geometry, described in `pick_filter.AngularGripper`.
- Approach directions of at most 30° from vertical.
- Transparent and reflective objects, which often have no valid depth, are only modelled by random missing regions.
