"""CNN(1-5 layers) -> FCN image ADP: a separate, additive visual family.

The image goes through a trainable CNN, the last-stage features are flattened
straight into a fully connected network, and ADP grows only that FCN's hidden
widths/depth. The CNN depth is chosen once per dataset on validation loss with a
fixed probe FCN (``select_cnn_depth``) and then reused by every ADP method.

This does not replace V01-V11. It reuses the native ADP controllers through the
same composite interface they already drive.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .checkpoint import stable_signature
from .config import SearchSettings
from .models import TabularMLP
from .tasks import ClassificationTask
from .training import StageTrainer
from .visual_inner import VisualResidualAdapter

SITE = "cnnfcn:head"
CHANNELS = (32, 64, 128, 256, 256)
DEPTH_CHOICES = (1, 2, 3, 4, 5)
POOLED_SIZE = 4
PROBE_WIDTHS = (64,)


class _BatchNorm2d(nn.BatchNorm2d):
    """BatchNorm2d that survives a one-sample training batch on a 1x1 map."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and x.shape[0] * x.shape[2] * x.shape[3] == 1:
            return nn.functional.batch_norm(
                x, self.running_mean, self.running_var, self.weight, self.bias, False, 0.0, self.eps)
        return super().forward(x)


@dataclass(frozen=True)
class CNNFCNSpec:
    input_channels: int
    classes: int
    image_height: int
    image_width: int
    conv_layers: int
    fixed_seed: int = 53
    site_id: str = SITE

    def __post_init__(self) -> None:
        if min(self.input_channels, self.classes, self.image_height, self.image_width) <= 0:
            raise ValueError("positive channels, classes and resolution required")
        if self.conv_layers not in DEPTH_CHOICES:
            raise ValueError("conv_layers must be in 1..5")
        if self.site_id != SITE:
            raise ValueError("CNN-FCN has one eligible growth site")


class ImageCNNFCN(VisualResidualAdapter):
    """Trainable CNN whose last features feed an ADP-grown FCN classifier."""

    SNAPSHOT_KIND = "visual-cnn-fcn-v1"

    def __init__(self, spec: CNNFCNSpec, hidden_widths: tuple[int, ...] = (4,)) -> None:
        nn.Module.__init__(self)
        if not hidden_widths or min(hidden_widths) <= 0:
            raise ValueError("FCN hidden widths must be positive")
        self.spec = spec
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(spec.fixed_seed))
            layers: list[nn.Module] = []
            in_channels = spec.input_channels
            height, width = spec.image_height, spec.image_width
            for out_channels in CHANNELS[: spec.conv_layers]:
                layers += [
                    nn.Conv2d(in_channels, out_channels, 3, padding=1),
                    _BatchNorm2d(out_channels),
                    nn.ReLU(),
                ]
                if min(height, width) >= 2:
                    layers.append(nn.MaxPool2d(2))
                    height, width = height // 2, width // 2
                in_channels = out_channels
            # A fixed output grid keeps the FCN input size independent of resolution.
            layers += [nn.AdaptiveAvgPool2d(POOLED_SIZE), nn.Flatten()]
            self.features = nn.Sequential(*layers)
        self.local_mlp = TabularMLP(
            in_channels * POOLED_SIZE * POOLED_SIZE,
            tuple(int(x) for x in hidden_widths),
            spec.classes,
            batch_norm=False,
        )
        self._frozen_baseline_sha256 = self.frozen_state_sha256()
        self._birth_generation = 0

    def _fixed_modules(self) -> tuple[nn.Module, ...]:
        return ()  # CNN and FCN both train; only the FCN architecture grows.

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        expected = (self.spec.input_channels, self.spec.image_height, self.spec.image_width)
        if images.ndim != 4 or tuple(images.shape[1:]) != expected:
            raise ValueError("images must be [B,C,H,W] matching the CNN-FCN spec")
        return self.local_mlp(self.features(images))

    def snapshot(self, *, cursor: int = 0) -> dict[str, object]:
        return {
            "kind": self.SNAPSHOT_KIND,
            "spec": asdict(self.spec),
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "hidden_widths": list(self.hidden_widths),
            "batch_norm": self.batch_norm,
            "growth_site": self.spec.site_id,
            "cursor": int(cursor),
            "generation": int(self._birth_generation),
            "frozen_sha256": self._frozen_baseline_sha256,
            "state_dict": copy.deepcopy(self.state_dict()),
        }

    @classmethod
    def from_snapshot(cls, payload: dict[str, object]) -> "ImageCNNFCN":
        if payload.get("kind") != cls.SNAPSHOT_KIND:
            raise ValueError("unsupported CNN-FCN snapshot kind")
        spec = CNNFCNSpec(**payload["spec"])
        with torch.random.fork_rng(devices=[]):
            model = cls(spec, tuple(int(x) for x in payload["hidden_widths"]))
        model.load_state_dict(payload["state_dict"], strict=True)
        model._width_cursor = int(payload.get("cursor", 0))
        model._birth_generation = int(payload.get("generation", 0))
        model.train(False)
        if (model.input_dim != int(payload["input_dim"])
                or model.output_dim != int(payload["output_dim"])):
            raise ValueError("restored CNN-FCN interface is incompatible")
        return model


def select_cnn_depth(
    *,
    input_channels: int,
    classes: int,
    image_height: int,
    image_width: int,
    train_x: Any,
    train_y: Any,
    valid_x: Any,
    valid_y: Any,
    settings: SearchSettings,
    cache_dir: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Pick CNN depth 1-5 by validation loss with a fixed probe FCN.

    The probe ignores the job's seed, FCN shape and growth criterion, so every
    ADP method on the same data and split reuses one choice. Ties go shallower.
    Test data is never passed in.
    """
    probe = SearchSettings(**{
        **settings.as_dict(),
        "seed": 0, "init_width": PROBE_WIDTHS[0], "init_depth": len(PROBE_WIDTHS),
        "expansion_criterion": "loss",
    })
    digest = hashlib.sha256()
    for item in (train_x, train_y, valid_x, valid_y):
        array = torch.as_tensor(item).detach().cpu().contiguous().numpy()
        digest.update(str((array.dtype, array.shape)).encode())
        digest.update(array.tobytes())
    ignored = {"device", "ex_k_width", "ex_k_depth", "patience_width_exp",
               "patience_depth_exp", "delta_width", "delta_depth", "max_width",
               "max_depth", "max_neurons", "max_candidates", "min_new_layer_width"}
    key = stable_signature({
        "version": "cnn-depth-probe-v1",
        "data": digest.hexdigest(),
        "channels": CHANNELS, "pooled": POOLED_SIZE, "widths": PROBE_WIDTHS,
        "settings": {k: v for k, v in probe.as_dict().items() if k not in ignored},
    })
    cache = Path(cache_dir) / f"{key}.json" if cache_dir is not None else None
    if cache is not None and cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))

    task = ClassificationTask()
    task.fit_targets(train_y)
    device = torch.device(probe.device)
    x_train = torch.as_tensor(train_x, dtype=torch.float32, device=device)
    x_valid = torch.as_tensor(valid_x, dtype=torch.float32, device=device)
    y_train = task.encode_targets(train_y, device=device)
    y_valid = task.encode_targets(valid_y, device=device)
    scores: dict[str, float] = {}
    with torch.random.fork_rng(devices=[]):
        for conv_layers in DEPTH_CHOICES:
            torch.manual_seed(0)
            model = ImageCNNFCN(CNNFCNSpec(
                input_channels, classes, image_height, image_width, conv_layers,
            ), PROBE_WIDTHS)
            stage = StageTrainer(task, probe, optimizer_kind="adam").train_stage(
                model, x_train, y_train, x_valid, y_valid,
            )
            scores[str(conv_layers)] = float(stage.best_score)
    result = {
        "selected_conv_layers": min(DEPTH_CHOICES, key=lambda n: (scores[str(n)], n)),
        "validation_loss_by_conv_layers": scores,
        "probe_hidden_widths": list(PROBE_WIDTHS),
        "selection_key": key,
    }
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, cache)
    return result
