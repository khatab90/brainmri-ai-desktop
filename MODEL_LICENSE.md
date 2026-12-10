# Model weights license and attribution

The two trained model files distributed with BrainMRI AI (`models/parts/*.safetensors.partNN`, assembled to
`src/brainmri/resources/models/*.safetensors`, and bundled in the Windows installer and portable package)
are **not** covered by the MIT License of the source code.

## ConvNeXt V2 Tiny (primary model) — CC BY-NC 4.0

- **License:** Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0),
  <https://creativecommons.org/licenses/by-nc/4.0/>. **Non-commercial use only.**
- **Derived from:** ConvNeXt V2 Tiny, FCMAE pre-trained, ImageNet-22k → ImageNet-1k fine-tuned weights by Meta
  Platforms, Inc. (S. Woo et al., "ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders",
  CVPR 2023), distributed through `timm` as `convnextv2_tiny.fcmae_ft_in22k_in1k` under CC BY-NC 4.0.
- **Changes:** the classification head was replaced with a 4-class head (glioma, meningioma, no tumor,
  pituitary tumor) and the whole network was fine-tuned on brain MRI slices (best validation epoch 9).
  The weights were converted losslessly from the original PyTorch checkpoint to safetensors.

## ResNet-50 (baseline model) — CC BY-NC 4.0 (for consistency), base weights BSD 3-Clause

- **Derived from:** torchvision ResNet-50 `IMAGENET1K_V2` weights (`resnet50.tv2_in1k` in `timm`), BSD 3-Clause
  License, Copyright (c) Soumith Chintala 2016 and the torchvision contributors.
- **Changes:** 4-class head, fine-tuned on the same data (best validation epoch 30).
- Distributed together with the primary model under CC BY-NC 4.0; the BSD 3-Clause notice of the base weights
  is retained in `licenses/torchvision-*` of the application bundle.

## Training data

Both models were fine-tuned on a de-duplicated merge of three public Kaggle datasets:

| Dataset | License stated on Kaggle |
|---|---|
| `masoudnickparvar/brain-tumor-mri-dataset` (Masoud Nickparvar) | CC BY 4.0 |
| `iashiqul/mri-image-based-brain-tumor-classification` | not stated ("Unknown") |
| `iashiqul/brain-tumor-mri-image-classification` | not stated ("Unknown") |

The two `iashiqul` datasets are largely re-packaged copies of the first one; 439 of the 5,486 training images
(8 %) came only from them. No dataset images are distributed with this software. The project owner reviewed
this licensing situation and chose to publish the weights for non-commercial research and education use.

## Use restrictions

Research and education only. The models are not a medical device and must not be used for clinical decisions.
