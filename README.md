# Grasp Diffusion

**Grasp prediction for an angular two-jaw gripper in cluttered scenes, from a single depth image**

![License](https://img.shields.io/badge/license-Apache--2.0-blue) ![Python](https://img.shields.io/badge/python-3.9%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-orange)

![Overview](figures/teaser.png)

*From left to right: the depth input shown as height, the 48 proposals per object, the grasps that are left after the checks (up to eight per object), and the best refined grasp of each object. Darker blue means a higher score.*

## Abstract

Picking objects from clutter requires a grasp that fits the object, avoids its neighbours and tolerates small position errors. Grasp Diffusion splits this into two tasks. A diffusion transformer proposes 48 continuous grasps for every object, and a small convolutional network scores each one from the surface around the jaws. The scoring network is trained on the proposals of the generator, so it learns to reject the generator's own mistakes. Both networks are trained only in simulation, on 34 kinds of objects with random size and deformation. In simulated picking from a moving conveyor, 302 of 324 picks succeeded (93 %), including 72 of 73 picks of unusual shapes and 37 of 38 picks of construction material that were never used in training. The model has not been tested on a real robot yet.

## Contents

[Installation](#installation) · [Quick start](#quick-start) · [Method](#method) · [Collision and stacking removal](#collision-and-stacking-removal) · [Training objects](#training-objects) · [Results](#results) · [Speed](#speed) · [Interface](#interface) · [Training](#training) · [Supported grippers](#supported-grippers) · [Repository](#repository) · [Limitations](#limitations) · [License](#license)

## Installation

Requires Python 3.9 or newer. For a GPU, first install the matching build of [PyTorch](https://pytorch.org/get-started/locally/). Then run this in the repository folder:

```
pip install -e .
```

This also installs [Pick Filter](https://github.com/Evan-github-account/pick-filter) from GitHub, so [git](https://git-scm.com) is needed. The weights are included in `weights/`.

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

The arguments and results are described in [Interface](#interface).

## Method

![Architecture](figures/fig1_architecture.png)

**Figure 1. Overview, with the real data of one object.** Points sampled from the depth image are encoded as tokens. The decoder turns noise into 48 grasps in 8 steps. A second network scores the height patch in front of the gripper for every grasp. Grasps that cannot be executed are removed first; then the best of the remaining ones are refined and checked again.

**Grasp.** A grasp is $(x, y, z, \psi, \ell_x, \ell_y, w)$: the tool centre point, the yaw, the lean of the approach direction (up to 30° from vertical) and the opening width. All values are continuous.

**Generator.** The input is 256 points on the object and 128 points around it, encoded into 48 tokens. Starting from Gaussian noise, the decoder predicts the clean grasps in 8 denoising steps with a cosine schedule.

**Discriminator.** A small CNN sees a 16 × 8 cm patch of the height map, aligned with the gripper, together with the pose. It is trained on proposals of the generator, good and bad.

**Removal.** A separate step then drops grasps that cannot be executed; see [below](#collision-and-stacking-removal).

**Refinement.** The best remaining grasps of each object move towards the middle of the region with high scores, so they tolerate position errors better. They are checked again afterwards, because they have moved.

![Networks](figures/fig2_networks.png)

**Figure 2. Network layers.** (a) Generator: 48 noisy grasps attend to 48 tokens of the object and become clean grasps. (b) One decoder block; the noise level $t$ scales and shifts the normalised features. (c) Discriminator: every solid is a feature map with its number of channels and its size; C joins the image features with the pose (height, lean along and across the jaws, total lean, opening width). The networks have 2.96 M and 0.49 M parameters.

![Denoising](figures/fig3_denoising.png)

**Figure 3. Denoising.** Top view of one object (dark grey) and its neighbours (light grey). Each line is one of the 48 grasps, drawn along the opening direction with its predicted width.

## Collision and stacking removal

The networks propose and score grasps for **every** object, including objects that lie under others. Whether a grasp can be executed is decided by a separate step, so that a pick does not disturb the pile. It is the package [Pick Filter](https://github.com/Evan-github-account/pick-filter), which is installed together with this one and can also be used without it. It combines geometric tests with a small network that finds objects below others, and it can be changed or switched off without touching the grasp networks.

![Removal](figures/fig4_removal.png)

**Figure 4. Before and after the removal.** Top: the best grasp of every object, straight from the model. Bottom: the grasps that remain, and the reason why the other objects have none (marks beyond the edge of the picture are not shown).

**Input:** height map, object id per cell, all proposed grasps. **Output:** the grasps that can be executed, and one reason for every object without any.

| Step | Test | Grasp is removed when |
|---|---|---|
| 1. Hidden areas | Cells the camera cannot see get the height of the highest cell beside them | never; this makes the next steps careful |
| 2. Stacking | A small network looks at the heights and outlines around each object. The geometric alternative compares the heights on both sides of its outline | the object lies below another one; geometric: something else is more than 1 cm higher along more than 12 % of the outline |
| 3. Open gripper | Place the fingers and the housing at the grasp and compare them with the height map | the gripper would have to be raised by 12 mm or more to stay clear |
| 4. Limits | Finger tips below the top of the object, opening, lean, score | less than 14 mm deep, an opening outside 20 to 125 mm, a lean over 30°, or a score of 0.02 or less |
| 5. Closing | Follow the finger tips from open to closed | a finger would sweep into another object |
| 6. Duplicates | Keep the highest scores | two better grasps lie within 25 mm, or the object already has 3 |

The two parts can be used on their own:

```python
proposals = net.propose(depth, K, T, area, labels)     # model only: every object, every grasp
grasps = net.remove_collisions(proposals)              # without the grasp networks
print(grasps["rejected"]["id"], grasps["rejected"]["reason"])
```

`predict` works in this order: find objects below others, generate and score grasps for the rest, check them, keep the highest scores, refine, check again, and return the best ones. Checking comes before choosing: otherwise an object whose highest scores are all blocked would get no grasp, although a lower one may be possible.

**Choosing the method.** `GraspPredictor` has an option for this step:

```python
net = GraspPredictor(removal="model")        # default: a small network finds objects below others
net = GraspPredictor(removal="geometry")     # heights beside the outline are compared instead
net = GraspPredictor(removal=None)           # no stacking and contact tests; only area, lean, width, depth, score and duplicates
```

The contact tests (steps 3 and 5) are geometric in both methods. If the network cannot be loaded, a warning is given and `"geometry"` is used. With `None`, a returned grasp may collide with other objects or belong to an object below another one, so use it only with a check of your own. On the command line: `python predict.py examples/scene_1.npz --removal geometry`.

![Stacking network](figures/fig5_stacking_network.png)

**Figure 5. Stacking network.** Input: five maps around each object, namely its height relative to the object and above the ground, the outline of the object, the outlines of the others, and cells without depth (three are shown). Every solid is a feature map with its number of channels and its size. Right: two objects of an example scene (blue) with their neighbours (orange).

The network has 0.12 M parameters. It was trained on 27,867 objects in 2,750 simulated piles. The contact forces in the simulator gave the labels: an object lies below another one if it carries more than 20 % of the other's weight. The test uses 300 new piles, and the unusual shapes in it were never used for training:

| Objects | Found by geometry | Found by the model | False alarms, geometry | False alarms, model |
|---|---|---|---|---|
| Household and packaging | 93 of 147 | 116 of 147 | 89 of 938 | 77 of 938 |
| Construction and demolition | 148 of 212 | 191 of 212 | 41 of 778 | 37 of 778 |
| Unusual shapes | 93 of 143 | 113 of 143 | 42 of 905 | 42 of 905 |
| **All** | **334 of 502 (67 %)** | **420 of 502 (84 %)** | **172 of 2,621 (6.6 %)** | **156 of 2,621 (6.0 %)** |

The model misses half as many objects. It still misses about one in six, because one view from above does not always show what lies on what.

**Does the pile stay in place?** In 180 further simulated piles, the best grasp of every object was executed from the untouched pile, with position errors:

| | No removal | Geometry | Model |
|---|---|---|---|
| Another object moved by more than 5 cm | 26.7 % | 14.3 % | 13.0 % |
| Another object taken along | 2.8 % | 0 % | 0 % |
| Successful picks | 82.3 % | 89.0 % | 89.3 % |
| Objects with a grasp left | 1,671 | 1,206 | 1,176 |

The success rate of the two methods is not measurably different. The grasps came from the networks of this repository; details and data are in the repository of Pick Filter.

**Is the stacking test justified?** To find out, the gripper also picked the objects that the geometric test removes, in 600 simulated piles with recorded movements of the robot arm and three tries per object:

| Object | Objects | Successful picks | Picks that lifted other objects too |
|---|---|---|---|
| Not below another one | 4,200 | 87.8 % | 0.2 % |
| Below another one, otherwise allowed | 461 | 79.0 % | 3.9 % |

Picking from below fails more often and drags other objects along, so the test stays. On a conveyor such an object becomes free once the one above it has been taken. Most objects without a grasp are blocked by contact as well, not by this test alone.

## Training objects

The networks were trained on 1,596 simulated scenes with 46,855 object views. The scenes contain 34 kinds of packaging and household objects:

| Group | Objects |
|---|---|
| Bottles and jugs | bottle, waisted bottle, milk bottle, milk jug, jug with handle, detergent bottle, trigger bottle, pump bottle |
| Cans and jars | drink can, food can, flat can, spray can, jar |
| Cartons and paper | carton, milk carton, juice box, box, cardboard sheet, paper roll, egg box, carrier bag |
| Containers | tray, cup, mug, bucket, basket, hinged box, multipack, pan |
| Flat, thin or soft | lid, bag, crumpled film, tube, hanger |

![Training objects](figures/fig6_training_objects.png)

**Figure 6. The 34 kinds of training objects,** shown with little deformation and not to scale. The prints are generic and show no real brands.

**Random deformation as data augmentation.** No two objects are the same. Every object gets random proportions, a random size and a random deformation:

| Variation | Range |
|---|---|
| Size | factor 0.75 to 1.32, in addition to the random proportions of each kind |
| Bend, twist and taper | random, applied smoothly to the whole object |
| Dents | 0 to 3 per object |
| Strength of the deformation | nearly intact, used or crushed (30 %, 45 % and 25 % of the objects), scaled by material: soft plastic and thin metal deform strongly, glass and steel hardly at all |

![Deformation](figures/fig7_deformation.png)

**Figure 7. Random size and deformation.** Left: the undeformed object. Right: random samples as used in the scenes, to the same scale within each row.

![Labels](figures/fig8_labels.png)

**Figure 8. Labels of one training scene.** From left to right: the depth input shown as height, the object outlines, the best label at every position (darker is better), and up to three of the best labelled grasps per object.

**Labels.** Labels come from the exact object geometry in the simulator. A grasp scores high when both jaws meet the same object, hold it by force closure at low friction and reach it without collision. The depth images contain simulated noise, blurred edges and missing regions.

## Results

All results were obtained in simulation. The picking tests used `removal="geometry"`; Figure 9 shows the default, `removal="model"`.

![Predictions](figures/fig9_predictions.png)

**Figure 9. Predictions on scenes not used for training.** Top: height computed from the depth image. Bottom: the best grasp per object. Objects without a mark have no grasp that passes all checks, or lie outside the requested area.

![Results](figures/fig10_results.png)

**Figure 10. Evaluation on scenes not used for training.** (a) Share of objects with at least one good grasp (label score above 0.4) among the 48 samples. (b) Mean label score of the grasp the discriminator chooses, the best of the 48 samples, and the best labelled grasp (1,811 object views). (c) Predicted score against the mean label score; bins with fewer than 100 grasps are left out.

**Picking from a moving conveyor with a simulated robot arm.** Two tests with different objects:

| Objects | First test | Second test, with construction material |
|---|---|---|
| Kinds used in training | 48 of 50 | 82 of 89 |
| Further cans, bottles and tubs, not used in training | 22 of 24 | 41 of 50 |
| Construction and demolition material, not used in training | – | 37 of 38 |
| Unusual shapes, not used in training (rings, cones, elbows, stars and others) | 22 of 22 | 50 of 51 |
| **All** | **92 of 96 (96 %)** | **210 of 228 (92 %)** |

The 95 % confidence intervals for all objects are about 90–98 % and 88–95 %. Both tests used the weights of this repository without the refinement step.

**Every object of a pile, with position errors.** This test is harder. The gripper picks every object that has an allowed grasp, each time from the untouched pile and with a random position error (standard deviation 12 mm, 6 mm and 6°). It was made twice, each time with 600 new piles and no refinement: with the gripper alone, which lifts the object and carries it sideways, and with recorded movements of the simulated robot arm on its way to the bin:

| Objects | Gripper alone | With the movements of the arm |
|---|---|---|
| Household objects and packaging, 34 trained and 15 further kinds | 88.7 % of 1,278 | 88.5 % of 1,295 |
| Construction and demolition material, not used in training | 87.7 % of 1,114 | 88.5 % of 1,203 |
| Unusual shapes, not used in training | 86.5 % of 1,635 | 88.0 % of 1,518 |
| **All** | **87.5 % of 4,027** | **88.3 % of 4,016** |

The 95 % confidence intervals for all objects are ±1 point. A random choice among the allowed grasps reached 86.9 % and 86.2 %. Most of the success therefore comes from the generated grasps and the contact checks, and only little from the score.

![Construction material](figures/fig11_construction_material.png)

**Figure 11. Construction and demolition material in the tests,** not to scale. The model has never seen these 12 kinds in training.

**More samples.** Every grasp is generated independently, so `Limits(samples=...)` can be raised without retraining. In 180 simulated piles with 1,797 objects:

| Grasps generated per object | Objects with an allowed grasp | Objects picked successfully |
|---|---|---|
| 48 (default) | 65.1 % | 58.2 % |
| 96 | 67.4 % | 59.6 % |
| 192 | 68.4 % | 60.8 % |
| 384 | 69.3 % | 61.8 % |

More objects get a grasp; the chosen grasps themselves do not become more reliable.

To recompute the numbers of Figure 10 (b) and of the tests:

```
python scripts/evaluate.py
```

## Speed

With a GPU, the networks and most of the geometry run on it. Small steps remain on the CPU because they are faster there, such as the median filter and connected regions. Without a GPU everything runs on the CPU. Both ways give the same height maps and grasps in the examples, up to rounding.

One image of 25 to 30 objects takes about 0.16 s on a laptop with an RTX 3050 Ti, everything included. The stacking network needs about 6 ms of that. Without the refinement (`Limits(along=0)`) it is faster.

## Interface

`GraspPredictor(weights, device, limits, removal="model", tool=None).predict(depth, K, T, area, labels=None, unknown=True)`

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
| `rejected` | best grasp of every object without an allowed one, with the `reason`; must not be executed. Objects below another one are only listed with `Limits(explain=True)`, because generating grasps for them takes time |

`Limits` sets the largest lean, the range of widths, the number of grasps generated (`samples`) and returned (`per_object`) per object, and the position errors assumed by the refinement.

## Training

Both networks can be trained with your own labelled frames. There are two ways:

| | [Fine-tuning](#fine-tuning) | [From nothing](#training-from-nothing) |
|---|---|---|
| Command | `python finetune.py data/` | `python train.py data/` |
| Starts from | the released networks | random weights |
| Labelled frames | from about 50 | hundreds, with labels on most objects |
| Use it for | your camera, your objects | a different gripper, or full control over the data |

### Label the data

1. Record colour and depth images from above, with the objects, light and heights of the later use.
2. Label good and bad grasps with [Grasp Annotator](https://github.com/Evan-github-account/grasp-annotator), a Windows program: 10 or more grasps per frame, a third or more of them bad.
3. Export the labels there (`Ctrl+E`). Each frame becomes one `.npz` file, which you can also write yourself:

| Entry | Content |
|---|---|
| `depth` (h, w) | depth image, integers in mm or floats in m, 0 = none |
| `K` (3, 3), `T` (3, 4), `area` (4) | as in [Interface](#interface) |
| `pose` (n, 7) | x, y, z of the tool centre point [m], yaw, lean x, lean y [rad], width [m] |
| `good` (n) | true or false |
| `labels` (h, w) | optional: object id per pixel, -1 = none |

### Fine-tuning

```
python finetune.py path/to/exported
python predict.py examples/scene_1.npz --weights weights/finetuned.pt
```

The generator learns from the good grasps, the discriminator from good and bad ones. To keep what they know, the networks also repeat their old answers; `--keep .3` gives your labels more weight, `--keep .7` less. The released weights are not changed.

As a check, the networks were fine-tuned with 95 simulated frames of construction material and household items, labelled automatically by a geometric rule: 76 frames for the training and 19 held-out ones with 1,467 grasps:

| | Before | After |
|---|---|---|
| Good label scored above bad one | 85.4 % | 87.5 % |
| Good labels that are proposed | 77.4 % | 77.6 % |
| Highest score is a good label | 45.5 % | 49.5 % |

The gain is small because the networks already knew this kind of image. The numbers were measured before mixed precision was added to the program. Fine-tuning with labels of real images has not been tested yet.

### Training from nothing

```
python train.py path/to/exported
python predict.py examples/scene_1.npz --weights weights/trained.pt
```

1. **Generator.** Noise is added to the good grasps of an object, and the network learns to restore them. Objects are turned, mirrored and made noisy at random (30,000 steps, `--steps`).
2. **Discriminator.** It learns to separate good from bad grasps by the height map between the jaws (15,000 steps, `--score-steps`).

Both use AdamW with a one-cycle schedule and a moving average of the weights. If the memory of the graphics card is too small, use a smaller `--batch` than 96.

The program has been tested to run and to write usable files, but a complete training with it has not been evaluated yet.

The released networks were trained in the same way with 1,596 simulated scenes in which all possible grasps were labelled, and the discriminator also learned from the generator's own grasps; see the [model card](MODEL_CARD.md#training).

### Is the result better?

Every fifth frame is kept out of the training. Both programs test the networks on these frames and print the numbers beside those of the released networks:

| Number | Meaning |
|---|---|
| Good label scored above bad one | 50 % = guessing, 100 % = perfect |
| Good labels that are proposed | how often the generator proposes a grasp close to a good label |
| Highest score is a good label | how often the best rated proposal is close to a good label |

"Close" means within 2 cm, 20° of yaw and 15° of lean. A grasp that nobody labelled counts as not good, so the last number is a lower limit. Use new weights only if the numbers improve, and test them on your robot at low speed first.

### Speed of the training

With a CUDA graphics card, both programs use mixed precision and keep all data on the card. Without one they run on the CPU, which is only practical for small tests; `--device cpu` forces it.

## Supported grippers

The model was trained and tested with an **angular gripper**: two jaws that swing about fixed shafts. A grasp only states the tool centre point, the orientation and the distance between the finger tips at contact, so a **parallel gripper** can use the same output format.

| | Angular gripper | Parallel gripper |
|---|---|---|
| Status | trained and tested in simulation | not tested |
| Finger motion | tips swing inwards and move forward while closing | tips move straight towards each other |
| `width` | converted to a jaw angle with `AngularGripper().jaw_angle(width)` | used directly as the finger distance |
| `pos` | lowest point the finger tips reach while closing | finger tips, at the same depth all the time |
| Contact checks | `pick_filter.AngularGripper` (default) | `pick_filter.ParallelGripper` |
| Weights | use as they are | usable as a starting point; retraining is recommended |

For a parallel gripper, give its size to the contact checks:

```python
from pick_filter import ParallelGripper

net = GraspPredictor(tool=ParallelGripper(opening=.08, length=.05))    # metres
```

Grasps wider than `opening` are removed; predicted widths reach up to 12.5 cm. The weights keep what they learned from the angular gripper, for example how much free space the open jaws need. Many parallel grippers need less space beside the object, so some possible grasps may be missed.

## Repository

```
grasp_diffusion/   networks, prediction, drawing (collision and stacking removal: package pick-filter)
weights/           trained weights
examples/          three simulated scenes that were not used for training
results/           evaluation data behind Figure 10 and the tables
scripts/           evaluation
figures/           all figures (PNG)
tests/             automatic tests
predict.py         command line example
finetune.py        continues the training with your own labelled frames
train.py           trains from nothing with your own labelled frames
MODEL_CARD.md      intended use, training details, evaluation
```

Run the tests with `pip install -e ".[dev]"` and `python -m pytest`. See [CONTRIBUTING.md](CONTRIBUTING.md) if you want to contribute.

## Limitations

- Not yet tested on a real robot. Expect a gap between simulated and real depth images, friction and object weight.
- Trained for one angular gripper with a maximum opening of about 17 cm. Parallel and other grippers need changes and have not been tested; see [Supported grippers](#supported-grippers).
- Trained with a camera looking down on a flat surface. Side grasps are not possible.
- The score estimates grasp quality from geometry. It is not the probability of success on a real robot.
- The stacking network misses about one in six objects that lie below another one.
- Always check reachability and collisions with your own robot before executing a grasp.
- The training data and the code of the original training are not included; you can [train the networks](#training) with your own.

## License

The code, weights, example scenes and figures are released under the [Apache License 2.0](LICENSE). You may use, modify and redistribute them, including commercially, if you keep the licence and copyright notices and state your changes. They come without warranty.
