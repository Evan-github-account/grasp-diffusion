# Grasp Diffusion

**Grasp prediction for an angular two-jaw gripper in cluttered scenes, from a single depth image**

![License](https://img.shields.io/badge/license-Apache--2.0-blue) ![Python](https://img.shields.io/badge/python-3.9%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-orange)

![Overview](figures/teaser.png)

*From left to right: the depth input shown as height, the 48 proposals per object, the grasps that are left after the checks (up to eight per object), and the best refined grasp of each object. Darker blue means a higher score.*

## Abstract

Picking objects from clutter requires a grasp that fits the object, avoids its neighbours and tolerates small position errors. Grasp Diffusion splits this into two tasks. A diffusion transformer proposes 48 continuous grasps for every object, and a small convolutional network scores each one from the surface around the jaws. Both were first trained on geometric grasp labels and then on the outcome of about 500,000 simulated picks, in which a robot arm lifts the object and carries it away. The score is therefore an estimate of the probability that a grasp holds. All training took place in simulation, on 61 kinds of objects and random shapes. In piles that were not used for training, 94.9 % of 3,880 picks succeeded, compared with 88.3 % for version 1.0.0; for unusual shapes that were never used in training it is 94.3 %. The model has not been tested on a real robot yet.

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

**Discriminator.** A small CNN sees a 16 × 8 cm patch of the height map, aligned with the gripper, together with the pose. It was trained on the outcome of simulated picks and estimates the probability that the grasp holds while the arm moves, position errors included.

**Removal.** A separate step then drops grasps that cannot be executed; see [below](#collision-and-stacking-removal).

**Refinement.** The best remaining grasps of each object move towards the middle of the region with high scores. They are checked again afterwards, because they have moved.

![Networks](figures/fig2_networks.png)

**Figure 2. Network layers.** (a) Generator: 48 noisy grasps attend to 48 tokens of the object and become clean grasps. (b) One decoder block; the noise level $t$ scales and shifts the normalised features. (c) Discriminator: its input is the height patch (3 maps), the position inside the patch (2) and the pose (5: height, lean along and across the jaws, total lean, opening width). Every solid is a feature map with its number of channels and its size; C joins the image features with the pose once more. The networks have 2.96 M and 1.68 M parameters.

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

The success rate of the two methods is not measurably different. The grasps came from the networks of version 1.0.0; details and data are in the repository of Pick Filter.

**Is the stacking test justified?** To find out, the gripper also picked the objects that the geometric test removes, in 600 simulated piles with recorded movements of the robot arm and three tries per object (measured with the networks of version 1.0.0):

| Object | Objects | Successful picks | Picks that lifted other objects too |
|---|---|---|---|
| Not below another one | 4,200 | 87.8 % | 0.2 % |
| Below another one, otherwise allowed | 461 | 79.0 % | 3.9 % |

Picking from below fails more often and drags other objects along, so the test stays. On a conveyor such an object becomes free once the one above it has been taken. Most objects without a grasp are blocked by contact as well, not by this test alone.

## Training objects

The labelled part of the training data consists of 2,992 simulated scenes with 87,870 object views. In addition, grasps were tried out in 5,000 simulated piles; see [How the networks were trained](#how-the-networks-were-trained). There are 61 kinds of objects and random shapes:

| Group | Objects |
|---|---|
| Bottles and jugs | bottle, waisted bottle, large bottle, square bottle, milk bottle, milk jug, jug with handle, detergent bottle, trigger bottle, pump bottle, squeeze bottle, pill bottle |
| Cans, tins and jars | drink can, slim can, tall can, crushed can, bottle can, plastic can, food can, flat can, spray can, paint can, fish tin, coffee tin, oil tin, jar, cream jar |
| Cartons and paper | carton, milk carton, juice box, box, cardboard sheet, paper roll, egg box, carrier bag |
| Containers | tray, cup, mug, tub, bucket, basket, hinged box, multipack, pan |
| Flat, thin or soft | lid, bag, crumpled film, tube, hanger |
| Construction and demolition | timber beam, plank, plywood, broken lath, stone, concrete, brick, tile, gypsum board, foam block, foam corner, PVC pipe |
| Random shapes | bodies put together at random, different every time |

![Training objects](figures/fig6_training_objects.png)

**Figure 6. The 61 kinds of training objects and three random shapes,** shown with little deformation and not to scale. The prints are generic and show no real brands.

**Random deformation as data augmentation.** No two objects are the same. Every object gets random proportions, a random size and a random deformation:

| Variation | Range |
|---|---|
| Size | factor of about 0.75 to 1.3, in addition to the random proportions of each kind |
| Bend, twist and taper | random, applied smoothly to the whole object |
| Dents | 0 to 3 per object |
| Strength of the deformation | nearly intact, used or crushed (30 %, 45 % and 25 % of the objects), scaled by material: soft plastic and thin metal deform strongly, glass and steel hardly at all |

![Deformation](figures/fig7_deformation.png)

**Figure 7. Random size and deformation.** Left: the undeformed object. Right: random samples as used in the scenes, to the same scale within each row.

![Labels](figures/fig8_labels.png)

**Figure 8. Labels of one training scene.** From left to right: the depth input shown as height, the object outlines, the best label at every position (darker is better), and up to three of the best labelled grasps per object.

**Geometric labels.** The labels of the scenes come from the exact object geometry in the simulator. A grasp scores high when both jaws meet the same object, hold it by force closure at low friction and reach it without collision. The depth images contain simulated noise, blurred edges and missing regions.

### How the networks were trained

1. **Geometric labels.** Both networks learned from the labelled scenes, the discriminator also from the generator's own grasps.
2. **Picks tried out.** The simulated gripper then tried grasps in 5,000 piles: about 72,000 grasps five times each and another 144,000 once. Every try had a random position error and a recorded movement of a robot arm that carried the object away.
3. **Discriminator.** It learned how often each grasp held, so it can tell a grasp that merely fits from one that also survives the movement. Its score was then adjusted to the success rate in 500 piles kept out of the training.
4. **Generator.** It was trained further with a mixture of grasps that held every time, its own grasps that the new discriminator rates highly, and geometric labels.

## Results

All results were obtained in simulation, on scenes and piles that were not used for training.

![Predictions](figures/fig9_predictions.png)

**Figure 9. Predictions with the default settings.** Top: height computed from the depth image. Bottom: the best grasp per object. Objects without a mark have no grasp that passes all checks, or lie outside the requested area.

![Results](figures/fig10_results.png)

**Figure 10. Test on new piles.** (a) Successful picks with 95 % confidence intervals. The axis starts at 70 %. (b) Predicted score against the share of successful picks; the dashed line is a perfect prediction, and groups with fewer than 40 picks are left out.

**Every object of a pile, carried by the arm.** The gripper picks every object that has an allowed grasp, each time from the untouched pile, with a random position error (standard deviation 12 mm, 6 mm and 6°) and a recorded movement of the simulated robot arm on its way to the bin. Both versions were tested on the same 600 piles, with `removal="geometry"` and no refinement:

| Objects | Version 1.0.0 | Version 1.1.0 |
|---|---|---|
| Household objects and packaging | 88.5 % of 1,295 | **96.9 % of 1,265** |
| Construction and demolition material | 88.5 % of 1,203 | **93.6 % of 1,153** |
| Unusual shapes, never used in training (rings, cones, elbows, stars and others) | 88.0 % of 1,518 | **94.3 % of 1,462** |
| **All** | **88.3 % of 4,016** | **94.9 % of 3,880** |
| All, random choice among the allowed grasps | 86.2 % | 91.5 % |

The 95 % confidence intervals for all objects are ±1.0 and ±0.7 points. The number of failed picks fell by more than half. Version 1.1.0 finds an allowed grasp for about 3 % fewer objects.

With the default `removal="model"`, version 1.1.0 was tested as published, on the same piles:

| Objects | Without refinement | With refinement (default) |
|---|---|---|
| Household objects and packaging | 95.5 % of 1,246 | 95.7 % of 1,246 |
| Construction and demolition material | 93.4 % of 1,113 | 93.5 % of 1,113 |
| Unusual shapes, never used in training | 93.8 % of 1,417 | 94.4 % of 1,417 |
| **All** | **94.3 % of 3,776** | **94.6 % of 3,776** |

The refinement makes no measurable difference with these networks.

**The score.** In version 1.1.0 it is close to the probability of success in this simulation: picks with scores above 0.9 succeeded in 97 to 98 % of the cases, depending on the settings. Between 0.5 and 0.8 it is too optimistic by up to about 25 points. If an object may also be left for later, for example because it can be seen again, a higher `Limits(min_score=...)` avoids uncertain picks. The default of 0.02 removes almost nothing.

**Picking from a moving conveyor with a simulated robot arm.** Here the gain in reliability has not been confirmed. In a comparison on 28 runs, which were also meant for tuning the lowest accepted score, both versions delivered 94 % of their picks to the bin; the new one made more of them in the same time:

| | Version 1.0.0, lowest score 0.25 | Version 1.1.0, lowest score 0.5 |
|---|---|---|
| Picks | 448 | 499 |
| Delivered to the bin | 420 (93.8 %) | 468 (93.8 %) |
| Objects lost on the way | 18 | 21 |

A final test on runs without any tuning was only made with version 1.0.0, in two parts: 92 of 96 (96 %) and 210 of 228 picks (92 %) succeeded.

**More samples.** Every grasp is generated independently, so `Limits(samples=...)` can be raised without retraining. With version 1.0.0, 384 instead of 48 grasps raised the share of objects with an allowed grasp from 65.1 % to 69.3 %, in 180 simulated piles; the chosen grasps did not become more reliable. This was not repeated with version 1.1.0.

To recompute the numbers of the tests from the files in `results/`:

```
python scripts/evaluate.py
```

## Speed

With a GPU, the networks and most of the geometry run on it. Small steps remain on the CPU because they are faster there, such as the median filter and connected regions. Without a GPU everything runs on the CPU. Both ways give the same height maps and grasps in the examples, up to rounding.

One image of 25 to 30 objects takes about 0.18 s on a laptop with an RTX 3050 Ti, everything included. The stacking network needs about 6 ms of that. Without the refinement (`Limits(along=0)`) it takes about 0.11 s.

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

`Limits` sets the largest lean, the range of widths, the number of grasps generated (`samples`) and returned (`per_object`) per object, and the lowest accepted score (`min_score`). `Limits(along=0)` switches the refinement off.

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
| Good label scored above bad one | 82.0 % | 85.6 % |
| Good labels that are proposed | 75.8 % | 76.6 % |
| Highest score is a good label | 25.2 % | 28.7 % |

The gain is small because the networks already knew this kind of image. The last number is low because the released networks rate grasps by whether they hold during the movement, not by the geometric rule used for these labels, and because grasps without a label count as not good. Fine-tuning with labels of real images has not been tested yet.

### Training from nothing

```
python train.py path/to/exported
python predict.py examples/scene_1.npz --weights weights/trained.pt
```

1. **Generator.** Noise is added to the good grasps of an object, and the network learns to restore them. Objects are turned, mirrored and made noisy at random (30,000 steps, `--steps`).
2. **Discriminator.** It learns to separate good from bad grasps by the height map between the jaws (15,000 steps, `--score-steps`).

Both use AdamW with a one-cycle schedule and a moving average of the weights. If the memory of the graphics card is too small, use a smaller `--batch` than 96.

The program has been tested to run and to write usable files, but a complete training with it has not been evaluated yet.

The released networks were first trained in a similar way with simulated scenes, and then with the outcome of simulated picks; see [How the networks were trained](#how-the-networks-were-trained). The second part needs a simulator and is not included.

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
results/           evaluation data behind Figure 10 and the tests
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
- The score is a probability of success in the simulation. On a real robot it can be off, so choose your own `min_score` there.
- The better success rate was measured on piles at rest. On the moving conveyor it has not been confirmed.
- The stacking network misses about one in six objects that lie below another one.
- Always check reachability and collisions with your own robot before executing a grasp.
- The training data and the code of the original training are not included; you can [train the networks](#training) with your own.

## License

The code, weights, example scenes and figures are released under the [Apache License 2.0](LICENSE). You may use, modify and redistribute them, including commercially, if you keep the licence and copyright notices and state your changes. They come without warranty.
