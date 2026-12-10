# Model weights license and attribution

The two trained model files distributed with BrainMRI AI (`models/parts/*.safetensors.partNN`, assembled to
`src/brainmri/resources/models/*.safetensors`, and bundled in the Windows installer and portable package)
are **not** covered by the MIT License of the source code. **Both fine-tuned weight sets are licensed under the
Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0),
<https://creativecommons.org/licenses/by-nc/4.0/> — non-commercial use only.**

## ConvNeXt V2 Tiny (primary model)

- **Derived from:** ConvNeXt V2 Tiny, FCMAE pre-trained and ImageNet-22k → ImageNet-1k fine-tuned weights,
  Copyright (c) Meta Platforms, Inc. and affiliates, released under CC BY-NC 4.0
  (<https://github.com/facebookresearch/ConvNeXt-V2>; S. Woo, S. Debnath, R. Hu, X. Chen, Z. Liu, I. S. Kweon,
  S. Xie, "ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders", CVPR 2023), obtained through
  `timm` as `convnextv2_tiny.fcmae_ft_in22k_in1k` (<https://huggingface.co/timm/convnextv2_tiny.fcmae_ft_in22k_in1k>).
- **Changes:** the 1000-class head was replaced with a 4-class head (glioma, meningioma, no tumor, pituitary tumor)
  and the whole network was fine-tuned on brain MRI slices (best validation epoch 9). The weights were converted
  losslessly from the original PyTorch checkpoint to safetensors (bit-identical tensors).
- **License:** CC BY-NC 4.0, as required by the license of the base weights.

## ResNet-50 (baseline model)

- **Derived from:** torchvision ResNet-50 `IMAGENET1K_V2` weights (`resnet50.tv2_in1k` in `timm`),
  BSD 3-Clause License, Copyright (c) Soumith Chintala 2016, and the torchvision contributors
  (<https://github.com/pytorch/vision>). The BSD 3-Clause text is in
  `packaging/third_party/torchvision-BSD-3-Clause.txt` and in `licenses/torchvision-*` of the application bundle.
- **Changes:** 4-class head, fine-tuned on the same data (best validation epoch 30), converted to safetensors.
- **License:** the fine-tuned weights are distributed under CC BY-NC 4.0 together with the primary model; the BSD
  3-Clause notice of the base weights is retained.

## Training data

Both models were fine-tuned on a de-duplicated merge of three public Kaggle datasets (18,321 files, 7,504 unique
images after exact and near-duplicate removal). **No dataset images are distributed with this software.**

| Dataset | Creator | License stated on Kaggle |
|---|---|---|
| [masoudnickparvar/brain-tumor-mri-dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) | Masoud Nickparvar | CC BY 4.0 |
| [iashiqul/mri-image-based-brain-tumor-classification](https://www.kaggle.com/datasets/iashiqul/mri-image-based-brain-tumor-classification) | iashiqul | not stated ("Unknown") |
| [iashiqul/brain-tumor-mri-image-classification](https://www.kaggle.com/datasets/iashiqul/brain-tumor-mri-image-classification) | iashiqul | not stated ("Unknown") |

The first dataset is itself a compilation. According to its description it combines the figshare brain tumor
dataset of J. Cheng et al. (CC BY 4.0), the SARTAJ brain tumor classification dataset (MIT) and the Br35H dataset
(listed as "© Original Authors", license not stated); all of its "no tumor" images come from Br35H. The two
`iashiqul` datasets are largely re-packaged copies of the same material; 439 of the 5,486 training images (8 %)
came only from them.

**Residual licensing risk:** parts of the training data (Br35H and the two `iashiqul` datasets) do not state a
license. The project owner reviewed this and chose to publish the fine-tuned weights for non-commercial research
and education use only. If you are a rights holder and object, please open an issue in this repository.

## Disclaimer of warranties

The model weights are provided "as is", without warranty of any kind, express or implied, including fitness for
a particular purpose. They are intended for research and education only, are not a medical device, and must not
be used for clinical decisions.
