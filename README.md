<h1 align="center">Human Interaction Pose Prior via Conditional Normalizing Flows</h1>

<p align="center">
  <b>Dmytro Maksymchuk</b><br>
  MSc Computer Science, Delft University of Technology<br>
  Computer Graphics &amp; Visualization Group
</p>

<p align="center">
  <a href="docs/HHI_Pose_Prior_CNF.pdf"><img src="https://img.shields.io/badge/Thesis-PDF-b31b1b?style=flat-square" alt="Thesis PDF"></a>
  <a href="todo_add_repo"><img src="https://img.shields.io/badge/TU%20Delft-Repository-00A6D6?style=flat-square" alt="TU Delft Repository"></a>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License"></a>
</p>

<p align="center">
  <img src="docs/images/cover_narrow.png" alt="Diverse reaction poses sampled from the interaction prior" width="90%">
</p>

<p align="center">
  <i>Given one observed person (grey), the prior samples diverse and plausible reactions for their partner.</i>
</p>

---

## Overview

Close physical interactions such as hugs, handshakes, and collaborative tasks are everywhere in daily life, yet 3D reconstruction methods still struggle to capture them. Most approaches treat each person independently, producing reconstructions where bodies intersect, drift apart, or collapse to averaged poses under occlusion. Without an explicit probability model over interactions, there is also no principled way to judge whether a reconstruction is plausible in the first place.

This work learns an **explicit probabilistic prior over close human-human interactions** using a conditional normalizing flow. The model captures how one person's pose and placement relate to their partner's, giving a **tractable, exact likelihood** that can be evaluated for any pair of poses in a single forward pass, with no iterative sampling chain and no variational lower bound.

### What the model does

| Capability | Description |
|:--:|:--|
| **Conditional generation** | Sample diverse, realistic reaction poses for one person given the other |
| **Plausibility scoring** | Assign an exact log-likelihood to any pair of poses and their relative placement |
| **Optimization prior** | Act as a differentiable regularizer in SMPLify-style image-to-mesh fitting |

---

## Method

The prior is defined over the [VPoser](https://github.com/nghorbani/human_body_prior) latent code of the **target** person together with the relative translation and orientation between the two bodies, conditioned on the VPoser latent of the **reference** person:

<p align="center">
  <code>p<sub>&phi;</sub>( z<sub>tgt</sub>, t<sub>rel</sub>, r<sub>rel</sub> | z<sub>ref</sub> )</code>
</p>

Because VPoser already encodes anatomically plausible single-person poses in a compact 32-dimensional space, the flow can focus entirely on interaction structure and multimodality rather than on the validity of joint angles.

Evaluating the density is a forward pass through the flow, using the change-of-variables formula.

<p align="center">
  <img src="docs/images/CNF_FW.png" alt="Forward pass of the conditional normalizing flow" width="85%">
</p>

Sampling a reaction is the inverse pass, mapping a draw from the conditional base distribution back into interaction space.

<p align="center">
  <img src="docs/images/CNF_BW.png" alt="Inverse pass of the conditional normalizing flow" width="85%">
</p>

**Architecture at a glance**

- 8 flow blocks, each with ActNorm, a RealNVP-style affine coupling layer, and a fixed random permutation
- Coupling networks are three-layer MLPs (hidden dim 128, ELU)
- Conditional diagonal Gaussian base distribution, with mean and scale predicted from the conditioning feature
- Trained symmetrically by maximum likelihood, so either person can serve as reference or target
- 304K trainable parameters (VPoser stays frozen at 936K)
- A sampling temperature trades diversity against conservatism at test time

---

## What it can do

### Generate diverse reactions

Conditioning on a single observed person (**grey**), the flow samples multiple qualitatively distinct reactions (**green**) rather than collapsing to one averaged prediction. Each row below is one reference person, with four independent samples drawn at temperature 0.5. Samples differ in pose **and** in spatial arrangement, since relative translation and orientation are modelled jointly with pose.

<table>
  <tr>
    <th width="25%">Sample 1</th>
    <th width="25%">Sample 2</th>
    <th width="25%">Sample 3</th>
    <th width="25%">Sample 4</th>
  </tr>
  <tr>
    <td><img src="docs/images/samples/cnf_sample_1_1_.png" alt="Reference 1, sample 1" width="100%"></td>
    <td><img src="docs/images/samples/cnf_sample_1_2_.png" alt="Reference 1, sample 2" width="100%"></td>
    <td><img src="docs/images/samples/cnf_sample_1_3_.png" alt="Reference 1, sample 3" width="100%"></td>
    <td><img src="docs/images/samples/cnf_sample_1_4_.png" alt="Reference 1, sample 4" width="100%"></td>
  </tr>
  <tr>
    <td><img src="docs/images/samples/cnf_sample_2_1_.png" alt="Reference 2, sample 1" width="100%"></td>
    <td><img src="docs/images/samples/cnf_sample_2_2_.png" alt="Reference 2, sample 2" width="100%"></td>
    <td><img src="docs/images/samples/cnf_sample_2_3_.png" alt="Reference 2, sample 3" width="100%"></td>
    <td><img src="docs/images/samples/cnf_sample_2_4_.png" alt="Reference 2, sample 4" width="100%"></td>
  </tr>
  <tr>
    <td><img src="docs/images/samples/cnf_sample_3_1_.png" alt="Reference 3, sample 1" width="100%"></td>
    <td><img src="docs/images/samples/cnf_sample_3_2_.png" alt="Reference 3, sample 2" width="100%"></td>
    <td><img src="docs/images/samples/cnf_sample_3_3_.png" alt="Reference 3, sample 3" width="100%"></td>
    <td><img src="docs/images/samples/cnf_sample_3_4_.png" alt="Reference 3, sample 4" width="100%"></td>
  </tr>
</table>

On the [Inter-X](https://liangxuy.github.io/inter-x/) test split, sampled reactions reach an average pairwise distance of **0.326**, confirming the model explores a wide region of pose space for the same reference person instead of concentrating on a single mode.

### Score how plausible an interaction is

Because the density is exact and normalized, any pair of bodies can be scored directly. Real interactions receive high log-likelihood, while corrupted ones are pushed down. Measured as binary discrimination on the Inter-X test set:

| Perturbation | ROC AUC | Pairwise accuracy |
|:--|:--:|:--:|
| Mismatched partner | 0.722 | 0.727 |
| Pose noise sigma=0.02 | 0.635 | 0.894 |
| Pose noise sigma=0.05 | 0.891 | 0.986 |
| Pose noise sigma=0.10 | 0.984 | 0.999 |
| Pose noise sigma=0.15 | 0.997 | 1.000 |

<p align="center">
  <img src="docs/images/results_posibility.png" alt="Log-probabilities for ground truth, noisy, and mismatched pairs" width="95%">
</p>

The score is geometrically meaningful, not just pose-aware. Orbiting one person around the other produces a smooth probability curve that peaks near the true configuration and falls off for placements that do not fit the interaction.

<p align="center">
  <img src="docs/images/rotation_sweep.png" alt="Log-probability as a function of rotation angle" width="85%">
</p>

### Guide 3D reconstruction from a single image

The log-density is differentiable, so it drops directly into a SMPLify-style optimization as a regularizer alongside a 2D keypoint term. It pulls the reconstruction toward plausible relative configurations where depth ambiguity and occlusion leave the image evidence under-constrained.

Refinement on [Hi4D](https://yifeiyin04.github.io/Hi4D/), starting from a BEV initialization, errors in millimetres:

| | Initialization | With the prior |
|:--|:--:|:--:|
| MPJPE | 74.06 | **73.62** |
| PA-MPJPE<sub>2p</sub> | 93.16 | **87.25** |

The gain concentrates in two-person PA-MPJPE, which is computed without root alignment and therefore measures how the two bodies are placed relative to each other, exactly the error that per-person metrics cannot see.

<p align="center">
  <img src="docs/images/image_to_mesh.png" alt="Image overlays and side views before and after prior-guided refinement" width="95%">
</p>

---

## Data

| Dataset | Used for | Notes |
|:--|:--|:--|
| [Inter-X](https://liangxuy.github.io/inter-x/) | Generation and plausibility scoring | 8,000+ two-person interaction sequences, 40 subjects, SMPL-X per frame |
| [Hi4D](https://yifeiyin04.github.io/Hi4D/) | Image-to-mesh optimization | ~100 sequences with synchronized multi-view RGB and SMPL-X fits |

Both datasets require separate registration and are not redistributed here.

---

## Built on

- [SMPL-X](https://smpl-x.is.tue.mpg.de/) and [VPoser](https://github.com/nghorbani/human_body_prior) for body representation and the pose latent space
- [BEV](https://github.com/Arthur151/ROMP) for two-person initialization
- [OpenPose](https://github.com/CMU-Perceptual-Computing-Lab/openpose) for 2D keypoint detection

---

## Citation

TODO

---

## Acknowledgments

Supervised by Dr. Petr Kellnhofer, with Dr. Luciano Cavalcante Siebert on the graduation committee. Carried out in the Computer Graphics &amp; Visualization group at TU Delft.

## License

Released under the MIT License. See [LICENSE](LICENSE) for details. Note that SMPL-X, VPoser, and the datasets above carry their own licenses and usage restrictions.
