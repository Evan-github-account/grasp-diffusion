# Model card: Grasp Diffusion 1.2.0

| | |
|---|---|
| Task | Grasps for an angular two-jaw gripper from one depth image |
| Gripper | Angular (trained and tested in simulation); parallel only after adaptation, not tested |
| Networks | Diffusion transformer (2.96 M parameters), CNN discriminator (1.68 M parameters) |
| File | `weights/grasp_diffusion.pt`, 18.6 MB |
| SHA-256 | `9dc27563c8ba32e02b7b3b3614c80e045d108d11011f61bace3ec4bc720eebd0` |
| Stacking network | in the package [Pick Filter](https://github.com/Evan-github-account/pick-filter), 0.12 M parameters; finds objects below others |
| Licence | Apache-2.0 |

## Intended use

Research, teaching and development of robotic picking from cluttered scenes, with a camera looking down on a flat surface. Commercial use is allowed.

The model is not a safety function. Do not use it as the only protection for people or equipment, and do not use it to grasp people or animals.

## Training data

- **Labelled scenes:** 2,992 scenes with 87,870 object views, rendered and labelled by a geometric rule in a physics simulator.
- **Picks tried out:** 9,000 simulated piles, with random position errors and recorded movements of a robot arm: about 72,000 grasps tried five times each, 144,000 once and 45,000 two or three times. The last ones come from 4,000 piles with severely damaged, soft and clear objects.

The objects are 65 kinds of packaging, household items, bags and film, 18 kinds of construction and demolition material and random shapes, all with random size, bends, twists and dents, many also folded, flattened, crumpled or torn; the [README](README.md#training-objects) lists them. The data contains no real images and no personal data. It is not part of this repository.

## Training

The networks were trained in stages. The last one continued from version 1.1.0:

| | Generator | Discriminator |
|---|---|---|
| Steps | 6,000 | 1,500, the best state on piles kept out of the training was used |
| Optimiser | AdamW, one-cycle schedule, peak rate 2e-4 | AdamW, one-cycle schedule, peak rate 6e-4 |
| Learns from | grasps that held every time (30 %), its own grasps with a high score (40 %), geometric labels (30 %) | how often each grasp held |
| Loss | Smooth L1 on the clean grasp, weighted by noise level | Binary cross-entropy |
| Augmentation | Rotation, mirroring, point and height noise | Mirroring, height noise |

Version 1.1.0 had been trained with the geometric labels first and then with the picks of 5,000 piles. The scores were adjusted to the success rate in 650 piles kept out of the training. The last stage took about one hour on a laptop GPU (RTX 3050 Ti, 4 GB), without the simulation of the picks.

## Evaluation

Successful picks in simulation. Run `python scripts/evaluate.py` to recompute the numbers from `results/`.

| Every object of 1,600 new piles | Successful picks |
|---|---|
| Household objects and packaging | 95.9 % of 1,114 |
| Severely damaged | 94.0 % of 978 |
| Damaged, with bags and film | 92.5 % of 895 |
| Damaged, with bags, film and clear items | 90.0 % of 893 |
| Mostly clear packaging | 89.2 % of 911 |
| Everything mixed with construction material | 92.9 % of 803 |
| Construction and demolition material | 95.0 % of 859 |
| Unusual shapes, never used in training | 95.3 % of 1,199 |
| **All** | **93.3 % of 7,652** |

Default settings, with position errors and movements of the simulated robot arm. The mean squared error of the score (Brier score) is 0.052. Version 1.1.0 reached 93.1 % on the same piles, which is not measurably different.

On a moving conveyor with a simulated robot arm, tested with version 1.1.0 only, 468 of 499 picks (93.8 %) were delivered. These 28 runs were also meant for tuning; a final conveyor test has not been made.

Objects below others, 300 new simulated piles: the stacking network finds 420 of 502 with 156 false alarms among 2,621 other objects; the geometric method finds 334 with 172 false alarms.

## Limitations

- Not tested on a real robot or with real depth images.
- The conveyor test was also meant for tuning; there is no separate final test yet.
- The score is a probability only in the simulation it was learned from.
- Valid for one gripper geometry, described in `pick_filter.AngularGripper`.
- Approach directions of at most 45° from vertical.
- Clear objects are picked less reliably (87.3 %). How a depth camera sees them is only an approximation in the simulation.
