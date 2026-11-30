"""Unstructured magnitude pruning for PyTorch modules inside YOLO models."""

from pathlib import Path


def prune_yolo(
    weights: str | Path, output: str | Path, amount: float = 0.2
) -> Path:
    """Prune Conv2d/Linear weights and save a YOLO checkpoint."""
    if not 0.0 <= amount < 1.0:
        raise ValueError("Pruning amount must be in [0, 1).")
    try:
        import torch
        import torch.nn.utils.prune as prune
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError("PyTorch and Ultralytics are required for pruning.") from exc

    model = YOLO(str(weights))
    modules = [
        (module, "weight")
        for module in model.model.modules()
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear))
    ]
    if not modules:
        raise ValueError("The loaded model contains no Conv2d or Linear layers.")
    prune.global_unstructured(
        modules, pruning_method=prune.L1Unstructured, amount=amount
    )
    for module, name in modules:
        prune.remove(module, name)

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output_path))
    return output_path
