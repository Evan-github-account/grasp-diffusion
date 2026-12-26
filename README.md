# Grasp Diffusion

**Grasp prediction for an angular two-jaw gripper in cluttered scenes, from a single depth image**

![License](https://img.shields.io/badge/license-Apache--2.0-blue) ![Python](https://img.shields.io/badge/python-3.9%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-orange)

![Overview](figures/teaser.png)

*From left to right: the depth input shown as height, the 48 proposals per object, the proposals with the highest scores, and the final grasp per object. Darker blue means a higher score.*

## Abstract

Picking objects from clutter requires a grasp that fits the object, avoids its neighbours and tolerates small position errors. Grasp Diffusion splits this into two tasks. A diffusion transformer proposes 48 continuous grasps for every object, and a small convolutional network scores each one from the surface around the jaws. The scoring network is trained on the proposals of the generator, so it learns to reject the generator's own mistakes. Both networks are trained only in simulation, on 34 kinds of objects with random size and deformation. In simulated picking from a moving conveyor, 302 of 324 picks succeeded (93 %), including 72 of 73 picks of unusual shapes and 37 of 38 picks of construction material that were never used in training. The model has not been tested on a real robot yet.

## Contents

[Installation](#installation) · [Quick start](#quick-start) · [Method](#method) · [Supported grippers](#supported-grippers) · [Training objects](#training-objects) · [Results](#results) · [Interface](#interface) · [Repository](#repository) · [Limitations](#limitations) · [License](#license)

## Installation

Requires Python 3.9 or newer. For a GPU, first install the matching build of [PyTorch](https://pytorch.org/get-started/locally/). Then run this in the repository folder:

```
pip install -e .
```

The weights are included in `weights/`.

## Quick start

```
python predict.py examples/scene_1.npz
python predict.py examples/scene_1.npz --depth-only
```

The first command uses the object outlines stored with the scene. The second finds the objects in the depth image itself. Both print the best grasps and draw them to `result.png`. A GPU is used when available; the CPU also works.

```python
from grasp_diffusion import GraspPredictor

net = GraspPredictor()
grasps = net.predict(depth, K, T, area, labels)
print(grasps["pos"][0], grasps["approach"][0], grasps["score"][0])
```

## Method

![Architecture](figures/fig1_architecture.png)

**Figure 1. Overview, with the real data of one object.** Points sampled from the depth image are encoded as tokens. The decoder turns noise into 48 grasps in 8 steps. A second network scores the height patch in front of the gripper for every grasp. The best grasps are refined and checked.

**Grasp.** A grasp is $(x, y, z, \psi, \ell_x, \ell_y, w)$: the tool centre point, the yaw, the lean of the approach direction (up to 30° from vertical) and the opening width. All values are continuous.

**Generator.** The input is 256 points on the object and 128 points around it, encoded into 48 tokens. Starting from Gaussian noise, the decoder predicts the clean grasps in 8 denoising steps with a cosine schedule.

**Discriminator.** A small CNN sees a 16 × 8 cm patch of the height map, aligned with the gripper, together with the pose. It is trained on proposals of the generator, good and bad.

**Refinement and checks.** The best grasps move towards the middle of the region with high scores, so they tolerate position errors better. Grasps that touch other objects, belong to an object lying under another one, or exceed the limits of the gripper are removed.

![Networks](figures/fig2_networks.png)

**Figure 2. Network layers.** (a) Generator: 48 noisy grasps attend to 48 tokens of the object and become clean grasps. (b) One decoder block; the noise level $t$ scales and shifts the normalised features. (c) Discriminator: every solid is a feature map with its number of channels and its size; C joins the image features with the pose (height, lean along and across the jaws, total lean, opening width).

![Denoising](figures/fig3_denoising.png)

**Figure 3. Denoising.** Top view of one object (dark grey) and its neighbours (light grey). Each line is one of the 48 grasps, drawn along the opening direction with its predicted width.

## Supported grippers

The model was trained and tested with an **angular gripper**: two jaws that swing about fixed shafts. A grasp only states the tool centre point, the orientation and the distance between the finger tips at contact, so a **parallel gripper** can use the same output format.

| | Angular gripper | Parallel gripper |
|---|---|---|
| Status | trained and tested in simulation | not tested |
| Finger motion | tips swing inwards and move forward while closing | tips move straight towards each other |
| `width` | converted to a jaw angle with `gripper.jaw_angle(width)` | used directly as the finger distance |
| `pos` | lowest point the finger tips reach while closing | finger tips, at the same depth all the time |
| Contact checks | match the gripper | must be adapted |
| Weights | use as they are | usable as a starting point; retraining is recommended |

To adapt the code to a parallel gripper, edit `grasp_diffusion/gripper.py`:

1. `tip_rise` returns `np.zeros_like(angle)`, because the tips do not move forward.
2. `tip_gap`, `jaw_angle` and `OPENING` describe the stroke of your gripper.
3. `body_points` describes the shape of your open fingers and housing. It is used to detect contact with other objects.

Also set `Limits(max_width=...)` to the stroke of your gripper; predicted widths reach up to 12.5 cm. The weights keep what they learned from the angular gripper, for example how much free space the open jaws need. Many parallel grippers need less space beside the object, so some possible grasps may be missed.

## Training objects

The networks were trained on 1,596 simulated scenes with 46,855 object views. The scenes contain 34 kinds of packaging and household objects:

| Group | Objects |
|---|---|
| Bottles and jugs | bottle, waisted bottle, milk bottle, milk jug, jug with handle, detergent bottle, trigger bottle, pump bottle |
| Cans and jars | drink can, food can, flat can, spray can, jar |
| Cartons and paper | carton, milk carton, juice box, box, cardboard sheet, paper roll, egg box, carrier bag |
| Containers | tray, cup, mug, bucket, basket, hinged box, multipack, pan |
| Flat, thin or soft | lid, bag, crumpled film, tube, hanger |

![Training objects](figures/fig4_training_objects.png)

**Figure 4. The 34 kinds of training objects,** shown with little deformation and not to scale. The prints are generic and show no real brands.

**Random deformation as data augmentation.** No two objects are the same. Every object gets random proportions, a random size and a random deformation:

| Variation | Range |
|---|---|
| Size | factor 0.75 to 1.32, in addition to the random proportions of each kind |
| Bend, twist and taper | random, applied smoothly to the whole object |
| Dents | 0 to 3 per object |
| Strength of the deformation | nearly intact, used or crushed (30 %, 45 % and 25 % of the objects), scaled by material: soft plastic and thin metal deform strongly, glass and steel hardly at all |

![Deformation](figures/fig5_deformation.png)

**Figure 5. Random size and deformation.** Left: the undeformed object. Right: random samples as used in the scenes, to the same scale within each row.

**Labels.** Labels come from the exact object geometry in the simulator. A grasp scores high when both jaws meet the same object, hold it by force closure at low friction and reach it without collision. The depth images contain simulated noise, blurred edges and missing regions.

## Results

All results were obtained in simulation.

![Predictions](figures/fig6_predictions.png)

**Figure 6. Predictions on scenes not used for training.** Top: height computed from the depth image. Bottom: the best grasp per object. Objects without a mark have no grasp that passes all checks, or lie outside the requested area.

![Results](figures/fig7_results.png)

**Figure 7. Evaluation on scenes not used for training.** (a) Share of objects with at least one good grasp (label score above 0.4) among the 48 samples. (b) Mean label score of the grasp the discriminator chooses, the best of the 48 samples, and the best labelled grasp (1,811 object views). (c) Predicted score against the mean label score; bins with fewer than 100 grasps are left out.

**Picking from a moving conveyor with a simulated robot arm.** Two tests with different objects:

| Objects | First test | Second test, with construction material |
|---|---|---|
| Kinds used in training | 48 of 50 | 82 of 89 |
| Further cans, bottles and tubs, not used in training | 22 of 24 | 41 of 50 |
| Construction and demolition material, not used in training | – | 37 of 38 |
| Unusual shapes, not used in training (rings, cones, elbows, stars and others) | 22 of 22 | 50 of 51 |
| **All** | **92 of 96 (96 %)** | **210 of 228 (92 %)** |

The 95 % confidence intervals for all objects are about 90–98 % and 88–95 %. Both tests used the weights of this repository without the refinement step.

**Every object of a pile, with position errors.** This test is harder. The gripper picks every object that has an allowed grasp, each time from the untouched pile and with a random position error (standard deviation 12 mm, 6 mm and 6°). It uses 600 new piles, the gripper without the arm, and no refinement:

| Objects | Successful picks |
|---|---|
| Household objects and packaging, 34 trained and 15 further kinds | 88.7 % of 1,278 |
| Construction and demolition material, not used in training | 87.7 % of 1,114 |
| Unusual shapes, not used in training | 86.5 % of 1,635 |
| **All** | **87.5 % of 4,027** |

In the same test, a random choice among the allowed grasps reached 86.9 %. Most of the success therefore comes from the generated grasps and the contact checks, and only little from the score.

![Construction material](figures/fig8_construction_material.png)

**Figure 8. Construction and demolition material in the tests,** not to scale. The model has never seen these 12 kinds in training.

To recompute the numbers of Figure 7 (b) and of the tests, and to redraw the figures:

```
python scripts/evaluate.py
pip install -e ".[figures]"
python scripts/make_figures.py
python scripts/make_architecture.py
```

## Interface

`GraspPredictor(weights, device, limits).predict(depth, K, T, area, labels=None, unknown=True)`

| Input | Meaning |
|---|---|
| `depth` | (h, w), metres, 0 = no measurement |
| `K` | (3, 3) camera matrix |
| `T` | (3, 4) transform from the camera's optical frame to the support plane, z up, plane at z = 0 |
| `area` | (x min, x max, y min, y max) in which grasps are wanted, metres |
| `labels` | optional (h, w), object id per pixel, −1 = none |
| `unknown` | also find objects without a label in the depth image |

| Output, best first | Meaning |
|---|---|
| `pos` | tool centre point, metres |
| `rot` | yaw and lean x, y, radians |
| `approach`, `opening` | unit vectors: approach direction and jaw opening direction |
| `width` | opening between the finger tips at contact, metres |
| `score` | 0 to 1 |
| `id` | object the grasp belongs to |
| `labels` | the object id per pixel that was used (not sorted) |

`Limits` sets the largest lean, the range of widths, the number of grasps per object and the position errors assumed by the refinement.

## Repository

```
grasp_diffusion/   networks, prediction, contact checks, gripper geometry, drawing
weights/           trained weights
examples/          three simulated scenes that were not used for training
results/           evaluation data behind Figure 7
scripts/           evaluation and figures
figures/           all figures (PNG)
tests/             automatic tests
predict.py         command line example
MODEL_CARD.md      intended use, training details, evaluation
```

Run the tests with `pip install -e ".[dev]"` and `python -m pytest`. See [CONTRIBUTING.md](CONTRIBUTING.md) if you want to contribute.

## Limitations

- Not yet tested on a real robot. Expect a gap between simulated and real depth images, friction and object weight.
- Trained for one angular gripper with a maximum opening of about 17 cm. Parallel and other grippers need changes and have not been tested; see [Supported grippers](#supported-grippers).
- Trained with a camera looking down on a flat surface. Side grasps are not possible.
- The score estimates grasp quality from geometry. It is not the probability of success on a real robot.
- Always check reachability and collisions with your own robot before executing a grasp.
- The training code and training data are not included.

## License

The code, weights, example scenes and figures are released under the [Apache License 2.0](LICENSE). You may use, modify and redistribute them, including commercially, if you keep the licence and copyright notices and state your changes. They come without warranty.
