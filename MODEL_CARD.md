# Model card: Grasp Diffusion 1.0

| | |
|---|---|
| Task | Grasps for an angular two-jaw gripper from one depth image |
| Gripper | Angular (trained and tested in simulation); parallel only after adaptation, not tested |
| Networks | Diffusion transformer (2.96 M parameters), CNN discriminator (0.49 M parameters) |
| File | `weights/grasp_diffusion.pt`, 13.8 MB |
| SHA-256 | `5c71fce32b19c328d1cecd7febd33362cd011c824d4238fff5eb9edc0e02f051` |
| Stacking network | in the package [Pick Filter](https://github.com/Evan-github-account/pick-filter), 0.12 M parameters; finds objects below others |
| Licence | Apache-2.0 |

## Intended use

Research, teaching and development of robotic picking from cluttered scenes, with a camera looking down on a flat surface. Commercial use is allowed.

The model is not a safety function. Do not use it as the only protection for people or equipment, and do not use it to grasp people or animals.

## Training data

1,596 scenes with 46,855 object views, rendered and labelled in a physics simulator. The data contains no real images and no personal data. The objects are 34 kinds of packaging and household items with random size, bends, twists and dents; the [README](README.md#training-objects) lists them all. The training data is not part of this repository.

## Training

| | Generator | Discriminator |
|---|---|---|
| Steps | 30,000 | 15,000 |
| Optimiser | AdamW, one-cycle schedule, peak rate 6e-4 | AdamW, one-cycle schedule, peak rate 2e-3 |
| Loss | Smooth L1 on the clean grasp, weighted by noise level | Binary cross-entropy on the label score |
| Augmentation | Rotation, mirroring, point and height noise | Mirroring, height noise |

Both use an exponential moving average of the weights and mixed precision. Together they trained in about 48 minutes on a laptop GPU (RTX 3050 Ti, 4 GB).

## Evaluation

1,811 object views from scenes not used for training. Run `python scripts/evaluate.py` to recompute the numbers.

| Metric | Value |
|---|---|
| Mean label score of the chosen grasp | 0.34 |
| Mean label score of the best of 48 samples | 0.62 |
| Mean label score of the best labelled grasp | 0.78 |

The gap between the first two rows shows the main weakness: the discriminator often misses the best sample.

Successful picks in simulation, `removal="geometry"`, no refinement:

| Test | Household objects | Construction material | Unusual shapes | All |
|---|---|---|---|---|
| Moving conveyor with a robot arm, first test | 70 of 74 | – | 22 of 22 | **92 of 96 (96 %)** |
| Moving conveyor with a robot arm, second test | 123 of 139 | 37 of 38 | 50 of 51 | **210 of 228 (92 %)** |
| Every object of a pile, position errors, gripper alone | 88.7 % | 87.7 % | 86.5 % | **87.5 % of 4,027** |
| Every object of a pile, position errors, movements of the arm | 88.5 % | 88.5 % | 88.0 % | **88.3 % of 4,016** |

Construction material and unusual shapes were not used in training. The raw data is in `results/`; the first conveyor test is only listed here and in the README.

Objects below others, 300 new simulated piles: the stacking network finds 420 of 502 with 156 false alarms among 2,621 other objects; the geometric method finds 334 with 172 false alarms. The picking tests in the README were made with the geometric method.

## Limitations

- Not tested on a real robot or with real depth images.
- Valid for one gripper geometry, described in `pick_filter.AngularGripper`.
- Approach directions of at most 30° from vertical.
- Transparent and reflective objects, which often have no valid depth, are only modelled by random missing regions.
