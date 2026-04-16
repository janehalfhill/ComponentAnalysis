"""Interpretability utilities: Grad-CAM and saliency maps for particle classifiers.

Use these to verify the model focuses on geologically meaningful regions
(e.g., vesicles, texture) rather than background or artifacts.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def compute_gradcam(
    model: Any,
    image_tensor: "torch.Tensor",
    target_class: int | None = None,
    layer_name: str | None = None,
    feat_tensor: "torch.Tensor | None" = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Grad-CAM heatmap for a ResNet-based classifier.

    Args:
        model: PyTorch model with .backbone (e.g. ResNet) and .main_head.
        image_tensor: Input image [1, C, H, W], already normalized.
        target_class: Class index to explain; if None, uses predicted class.
        layer_name: ResNet layer to use; default "layer4" (last conv before FC).

    Returns:
        heatmap: [H, W] float array, 0..1 normalized.
        overlay: [H, W, 3] RGB overlay for visualization.
    """
    try:
        import torch
    except ImportError:
        raise RuntimeError("PyTorch required for Grad-CAM. Install torch.") from None

    model.eval()
    image_tensor = image_tensor.detach()
    if image_tensor.requires_grad:
        image_tensor.requires_grad_(True)
    else:
        image_tensor.requires_grad_(True)

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def _save_activation(module: Any, _input: Any, output: torch.Tensor) -> None:
        activations.append(output.detach())

    def _save_gradient(module: Any, _grad_input: Any, grad_output: torch.Tensor) -> None:
        gradients.append(grad_output[0].detach())

    backbone = getattr(model, "backbone", None)
    if backbone is None:
        raise ValueError("Model has no .backbone attribute (expected HybridResNet18)")

    target_layer = getattr(backbone, "layer4", None)
    if target_layer is None:
        target_layer = getattr(backbone, "layer3", backbone.layer2 if hasattr(backbone, "layer2") else None)
    if target_layer is None:
        raise ValueError("Could not find layer4/layer3 on backbone")

    handle_fwd = target_layer.register_forward_hook(_save_activation)
    handle_bwd = target_layer.register_full_backward_hook(_save_gradient)

    try:
        out_main, _ = model(image_tensor, feat_tensor)
        if target_class is None:
            target_class = int(out_main.argmax(dim=1).item())
        model.zero_grad()
        out_main[0, target_class].backward()

        if not activations or not gradients:
            raise RuntimeError("No activations/gradients captured")

        acts = activations[0][0]
        grads = gradients[0][0]
        weights = grads.mean(dim=(1, 2))
        cam = (weights[:, None, None] * acts).sum(dim=0)
        cam = torch.relu(cam)
        cam = cam.cpu().numpy()
        cam = np.maximum(cam, 0)
        if cam.max() > 0:
            cam = cam / float(cam.max())
        heatmap = np.float32(cam)

        h, w = image_tensor.shape[2], image_tensor.shape[3]
        import cv2
        heatmap_resized = cv2.resize(heatmap, (w, h))
        heatmap_resized = np.clip(heatmap_resized, 0, 1)

        img_np = image_tensor[0].detach().cpu().numpy().transpose(1, 2, 0)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_np = img_np * std + mean
        img_np = np.clip(img_np, 0, 1)
        img_uint8 = (img_np * 255).astype(np.uint8)

        heatmap_colored = cv2.applyColorMap((heatmap_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        overlay = (0.5 * img_uint8 + 0.5 * heatmap_colored).astype(np.uint8)
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)

        return heatmap_resized, overlay
    finally:
        handle_fwd.remove()
        handle_bwd.remove()


def compute_saliency_map(
    model: Any,
    image_tensor: "torch.Tensor",
    target_class: int | None = None,
    feat_tensor: "torch.Tensor | None" = None,
) -> np.ndarray:
    """Compute input-gradient saliency map (vanilla backprop).

    Args:
        model: PyTorch model.
        image_tensor: Input [1, C, H, W], must require_grad.
        target_class: Class to explain; if None, uses predicted class.

    Returns:
        saliency: [H, W] magnitude of gradient per pixel.
    """
    try:
        import torch
    except ImportError:
        raise RuntimeError("PyTorch required. Install torch.") from None

    model.eval()
    if not image_tensor.requires_grad:
        image_tensor = image_tensor.clone().detach().requires_grad_(True)

    out_main, _ = model(image_tensor, feat_tensor)
    if target_class is None:
        target_class = int(out_main.argmax(dim=1).item())
    model.zero_grad()
    out_main[0, target_class].backward()

    sal = image_tensor.grad.abs().sum(dim=1)[0].cpu().numpy()
    if sal.max() > 0:
        sal = sal / float(sal.max())
    return np.float32(sal)


def explain_grain_from_mask(
    image_path: Path,
    mask_path: Path,
    label_id: int,
    checkpoint_path: Path,
    output_dir: Path,
    class_names: list[str],
    use_gpu: bool = True,
) -> dict | None:
    """Extract a grain crop from a labeled mask, run Grad-CAM + saliency, and save overlays.

    Use this when the user has a full image + mask and wants to see "why" the model
    predicted a given class for a specific grain.

    Args:
        image_path: Path to full image.
        mask_path: Path to label mask.
        label_id: Label ID of the grain to explain.
        checkpoint_path: Path to best_model.pt.
        output_dir: Directory to save overlays.
        class_names: Class names for display.
        use_gpu: Use CUDA if available.

    Returns:
        Dict with gradcam_overlay_path, saliency_map_path, predicted_class, etc.; or None on error.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        from skimage import io

        from .backend_pipeline import _normalize_to_uint8
    except ImportError:
        return None

    img = _normalize_to_uint8(io.imread(str(image_path)))
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=-1)
    img = img[..., :3]
    labels = np.squeeze(io.imread(str(mask_path)))
    if labels.ndim != 2:
        return None
    labels = labels.astype(np.int32, copy=False)

    ys, xs = np.where(labels == int(label_id))
    if ys.size == 0:
        return None
    pad = 6
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(labels.shape[0], int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(labels.shape[1], int(xs.max()) + 1 + pad)
    crop = img[y0:y1, x0:x1].copy()
    local = labels[y0:y1, x0:x1] == int(label_id)
    crop[~local] = 0
    import cv2

    crop_rs = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA)
    crop_path = output_dir / f"grain_{label_id}_crop.png"
    cv2.imwrite(str(crop_path), cv2.cvtColor(crop_rs, cv2.COLOR_RGB2BGR))

    try:
        return save_interpretability_figure(
            image_path=crop_path,
            output_path=output_dir,
            checkpoint_path=Path(checkpoint_path),
            class_names=class_names,
            use_gpu=use_gpu,
        )
    except Exception:
        return None


def save_interpretability_figure(
    image_path: Path,
    output_path: Path,
    checkpoint_path: Path,
    class_names: list[str],
    use_gpu: bool = True,
) -> dict:
    """Generate and save Grad-CAM + saliency for an image using a trained checkpoint.

    Args:
        image_path: Path to particle crop image.
        output_path: Directory to save overlay images.
        checkpoint_path: Path to best_model.pt.
        class_names: List of class names for labeling.
        use_gpu: Use CUDA if available.

    Returns:
        Dict with paths to saved figures and predicted class.
    """
    try:
        import torch
        from PIL import Image
        from torchvision import models, transforms
    except ImportError as e:
        raise RuntimeError("PyTorch and torchvision required.") from e

    from .backend_pipeline import _extract_crop_features, _normalize_to_uint8
    from skimage import io

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(str(checkpoint_path), map_location="cpu")
    model_classes = [str(x).strip().lower() for x in ckpt.get("classes", [])]
    hybrid_enabled = bool(ckpt.get("hybrid_model", False))
    morph_dim = int(ckpt.get("morph_feature_dim", 0))
    mean = ckpt.get("normalize_mean", [0.485, 0.456, 0.406])
    std = ckpt.get("normalize_std", [0.229, 0.224, 0.225])
    feat_mean = np.asarray(ckpt.get("feature_mean", []), dtype=np.float32)
    feat_std = np.asarray(ckpt.get("feature_std", []), dtype=np.float32)

    img = _normalize_to_uint8(io.imread(str(image_path)))
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=-1)
    img = img[..., :3]
    img_pil = Image.fromarray(img)
    transform = transforms.Compose(
        [
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    x = transform(img_pil).unsqueeze(0)
    x.requires_grad_(True)

    feat = np.zeros((morph_dim,), dtype=np.float32)
    if hybrid_enabled and morph_dim > 0:
        crop_feat = _extract_crop_features(crop_rgb=img, local_mask=None)
        n = min(len(crop_feat), morph_dim)
        feat[:n] = crop_feat[:n]
        feat = (feat - feat_mean) / np.where(feat_std <= 1e-8, 1.0, feat_std)
    feat_t = torch.from_numpy(feat.astype(np.float32)).unsqueeze(0)

    class _HybridResNet18(torch.nn.Module):
        def __init__(self, num_classes: int, morph_feature_dim: int, hybrid_enabled_model: bool):
            super().__init__()
            base = models.resnet18(weights=None)
            base.fc = torch.nn.Identity()
            self.backbone = base
            self.hybrid_enabled = bool(hybrid_enabled_model and morph_feature_dim > 0)
            self.morph_feature_dim = int(morph_feature_dim if self.hybrid_enabled else 0)
            if self.hybrid_enabled:
                self.morph_branch = torch.nn.Sequential(
                    torch.nn.Linear(self.morph_feature_dim, 128),
                    torch.nn.ReLU(inplace=True),
                    torch.nn.Dropout(0.25),
                    torch.nn.Linear(128, 64),
                    torch.nn.ReLU(inplace=True),
                )
                head_in = 512 + 64
            else:
                self.morph_branch = None
                head_in = 512
            self.fusion = torch.nn.Sequential(
                torch.nn.Linear(head_in, 256),
                torch.nn.ReLU(inplace=True),
                torch.nn.Dropout(0.25),
            )
            self.main_head = torch.nn.Linear(256, int(num_classes))
            self.crystal_head = torch.nn.Linear(256, 2)

        def forward(self, x_img: torch.Tensor, x_feat: torch.Tensor | None = None):
            img_feat = self.backbone(x_img)
            if self.hybrid_enabled and x_feat is not None:
                morph = self.morph_branch(x_feat)
                z = torch.cat([img_feat, morph], dim=1)
            else:
                z = img_feat
            fused = self.fusion(z)
            return self.main_head(fused), self.crystal_head(fused)

    model = _HybridResNet18(
        num_classes=len(model_classes),
        morph_feature_dim=morph_dim,
        hybrid_enabled_model=hybrid_enabled,
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
    model = model.to(device)
    model.eval()

    x = x.to(device)
    feat_t = feat_t.to(device)
    with torch.no_grad():
        out_main, _ = model(x, feat_t)
        pred_idx = int(out_main.argmax(dim=1).item())
        pred_class = model_classes[pred_idx] if pred_idx < len(model_classes) else "unknown"

    x_for_grad = x.clone().detach().requires_grad_(True)
    heatmap, overlay = compute_gradcam(
        model, x_for_grad, target_class=pred_idx, feat_tensor=feat_t
    )
    saliency = compute_saliency_map(
        model, x.clone().detach().requires_grad_(True), target_class=pred_idx, feat_tensor=feat_t
    )

    import cv2
    stem = Path(image_path).stem
    overlay_path = output_path / f"{stem}_gradcam_overlay.png"
    saliency_path = output_path / f"{stem}_saliency.png"
    cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(saliency_path), (saliency * 255).astype(np.uint8))

    return {
        "image_path": str(image_path),
        "predicted_class": pred_class,
        "predicted_index": pred_idx,
        "gradcam_overlay_path": str(overlay_path),
        "saliency_map_path": str(saliency_path),
    }
