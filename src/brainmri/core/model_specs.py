"""Static description of the two trained models (architecture, role, Grad-CAM layer)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    role: str                 # "primary" or "baseline"
    timm_name: str            # exact timm architecture/weights tag used in training
    create_kwargs: tuple      # extra timm.create_model kwargs used in training, as (name, value) pairs
    gradcam_layer: str        # attribute path of the Grad-CAM target module
    gradcam_layer_label: str


CONVNEXT = ModelSpec(
    key="convnextv2_tiny",
    display_name="ConvNeXt V2 Tiny",
    role="primary",
    timm_name="convnextv2_tiny.fcmae_ft_in22k_in1k",
    create_kwargs=(("drop_path_rate", 0.1),),   # identity at inference; kept for an identical module tree
    gradcam_layer="stages.3",
    gradcam_layer_label="stages[3] (last ConvNeXt V2 stage, 768 x 7 x 7)",
)
RESNET = ModelSpec(
    key="resnet50",
    display_name="ResNet-50",
    role="baseline",
    timm_name="resnet50.tv2_in1k",
    create_kwargs=(),
    gradcam_layer="layer4",
    gradcam_layer_label="layer4 (last residual stage, 2048 x 7 x 7)",
)
MODEL_SPECS: dict[str, ModelSpec] = {CONVNEXT.key: CONVNEXT, RESNET.key: RESNET}
PRIMARY_KEY = CONVNEXT.key
BASELINE_KEY = RESNET.key

# Plain names shown to end users (screens, reports, exported images). Architecture names stay internal:
# they appear only in logs, tests and the developer diagnostics window.
USER_LABELS: dict[str, str] = {PRIMARY_KEY: "Primary analysis", BASELINE_KEY: "Second opinion"}
