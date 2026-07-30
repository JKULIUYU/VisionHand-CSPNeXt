# Pruned MMPose Runtime for VisionModel2

This directory is a source-level subset of MMPose retained for the
RTMPose-M Hand5 inference path used by VisionModel2.

## Upstream

- Project: OpenMMLab MMPose
- Upstream commit: `759b39c13fea6ba094afc1fa932f51dc1b11cbf9`
- License: Apache License 2.0

The original license files are retained in this directory. This subset keeps
the upstream copyright and license terms.

## Retained

- Top-down pose estimator and pose data preprocessor
- RTMCCHead and required RTMCC/transformer utilities
- SimCC codec and decoding utilities
- KL discretization loss required by the model definition
- Image loading, bounding-box transform, affine crop, and input packing
- Pose data structures, registries, inference API, and required metrics helpers

## Removed

- Training and conversion tools
- Dataset implementations and annotations
- Tests, documentation, demos, and CI configuration
- Unrelated model heads, losses, codecs, backbones, and pose tasks
- 3D pose, whole-body, face, animal, and other non-Hand5 configurations

The runnable model configurations are maintained at the project root in
`configs/`. RTMDet-Nano Hand is supplied by the pinned MMDetection dependency;
its project configuration is `configs/rtmdet_nano_hand.py`.
