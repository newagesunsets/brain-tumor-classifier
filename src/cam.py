import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from .config import IMG_SIZE

def _last_conv2d(module: nn.Module) -> tuple[str, nn.Module] | tuple[None, None]:
    """
    Walk all named modules and return the LAST Conv2d we find.
    Prefer non-1x1 kernels; if none, fall back to the last Conv2d of any size.
    """
    convs = [(n, m) for n, m in module.named_modules() if isinstance(m, nn.Conv2d)]
    if not convs:
        return None, None
    # Prefer non-1x1
    non_1x1 = [(n, m) for n, m in convs if getattr(m, "kernel_size", None) != (1, 1)]
    return (non_1x1[-1] if non_1x1 else convs[-1])

class GradCAM:
    def __init__(self, model: nn.Module, target_layer_name: str | None = None):
        """
        If target_layer_name is None, we auto-pick the last Conv2d in the model.
        You can still pass an explicit name if you want.
        """
        self.model = model.eval()
        self.activations = None
        self.gradients = None

        if target_layer_name is None:
            # Prefer layers inside the backbone if present
            backbone = getattr(self.model, "backbone", self.model)
            name, layer = _last_conv2d(backbone)
            if name is None:
                # Fallback: search the whole model
                name, layer = _last_conv2d(self.model)
            if name is None:
                raise RuntimeError("No Conv2d layers found for Grad-CAM.")
            self.target_layer_name = f"backbone.{name}" if backbone is getattr(self.model, "backbone", None) else name
            self.layer = layer
        else:
            # Resolve the named module exactly
            named = dict(self.model.named_modules())
            if target_layer_name not in named:
                raise KeyError(f"Target layer '{target_layer_name}' not found. "
                               f"Use GradCAM(model) with auto-detect or list names via model.named_modules().")
            self.target_layer_name = target_layer_name
            self.layer = named[target_layer_name]

        # Hooks
        self.layer.register_forward_hook(self._forward_hook)
        # full backward hook is correct for modern PyTorch
        self.layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, _module, _inp, out):
        self.activations = out.detach()

    def _backward_hook(self, _module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    @torch.no_grad()
    def _to_heatmap(self, cam: np.ndarray) -> np.ndarray:
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-7)
        cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
        cam = (cam * 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(cam, cv2.COLORMAP_JET)
        return cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
        """
        x: tensor [1, 3, H, W]
        Returns an RGB heatmap ndarray of shape [H, W, 3].
        """
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(torch.argmax(logits, dim=1).item())
        score = logits[:, class_idx]
        score.backward(retain_graph=True)

        # activations: [B,C,H',W'], gradients: [B,C,H',W']
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # [B,C,1,1]
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # [B,1,H',W']
        cam = F.relu(cam)[0, 0].cpu().numpy()
        return self._to_heatmap(cam)
