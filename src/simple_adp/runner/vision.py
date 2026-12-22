"""Opt-in coordinated vision dataset/model adapters for V01 ADP heads.

Never selected by the default legacy suite. Explicit task group 'vision'
activates routes; only the 'vision' dataset provider pairs with these routes.
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

from ..config import SearchSettings
from ..registry import MODEL_REGISTRY
from ..tasks import ClassificationTask
from ..vision_data import make_image_partitions, load_torchvision_partitions
from ..visual import VisualADPEstimator
from ..visual_accounting import visual_parameter_accounting
from ..visual_compute import visual_linear_conv_macs
from ..visual_metrics import visual_calibration_metrics
from ..visual_memory import visual_model_tensor_payload
from ..visual_resources import visual_process_resource_snapshot, visual_fit_resource_window
from ..visual_inner import ResidualAdapterSpec
from ..visual_cnn_fcn import CNNFCNSpec, select_cnn_depth
from ..visual_native_ffn import NativeFFNSpec
from ..visual_mixer import MixerSpec
from ..visual_multistage import MultistageSpec
from ..visual_adapter_bank import BankSpec, VisualAdapterBank
from ..visual_multistage_schedule import ScheduledMultistageSpec
from ..visual_search import SUPPORTED_V02_METHODS, VisualResidualSearch
from .artifacts import estimator_model_path
from .datasets import DatasetTaskRef, PreparedTaskData
from .plan import SplitSpec, _sha_indices
from .route import ModelRoute


class VisionDatasetProvider:
    """Separate raw-image data, including an offline deterministic smoke set."""

    name = "vision"
    suites = ("toy", "cifar10", "cifar100", "fashion_mnist")

    def list_tasks(self, suite: str) -> list[DatasetTaskRef]:
        if suite not in self.suites:
            raise ValueError(f"unknown vision suite {suite!r}")
        return [DatasetTaskRef(self.name, suite, suite + "-v01")]

    @staticmethod
    def _limit(name: str) -> int | None:
        value = os.environ.get(name, "").strip()
        if not value:
            return None
        parsed = int(value)
        if parsed <= 0:
            raise ValueError(f"{name} must be a positive integer")
        return parsed

    @staticmethod
    def _toy():
        rng = np.random.default_rng(1101)
        x = rng.integers(0, 60, size=(48, 1, 8, 8), dtype=np.uint8)
        y = np.array([0, 1] * 24, dtype=np.int64)
        x[y == 1] += 150
        tx = rng.integers(0, 60, size=(16, 1, 8, 8), dtype=np.uint8)
        ty = np.array([0, 1] * 8, dtype=np.int64)
        tx[ty == 1] += 150
        return make_image_partitions(
            x, y, tx, ty, source="synthetic-vision-smoke",
            revision="toy-v01-seed1101", seed=11,
        )

    def load_task(self, ref: DatasetTaskRef) -> PreparedTaskData:
        if ref.provider != self.name or ref.suite not in self.suites:
            raise ValueError("task ref does not identify a supported vision dataset")
        if ref.task_id != ref.suite + "-v01":
            raise ValueError("unknown vision task ID")
        if ref.suite == "toy":
            parts = self._toy()
        else:
            root = os.environ.get("SIMPLE_ADP_VISION_ROOT", "data/vision")
            parts = load_torchvision_partitions(
                ref.suite, root, download=False, seed=11,
                train_limit=self._limit("SIMPLE_ADP_VISION_TRAIN_LIMIT"),
                validation_limit=self._limit("SIMPLE_ADP_VISION_VALID_LIMIT"),
                test_limit=self._limit("SIMPLE_ADP_VISION_TEST_LIMIT"),
            )
        train, valid, test = parts.fit_indices, parts.validation_indices, parts.evaluation_indices
        X = np.concatenate((
            parts.train_images[train], parts.train_images[valid], parts.test_images[test],
        ), axis=0)
        y = np.concatenate((
            parts.train_labels[train], parts.train_labels[valid], parts.test_labels[test],
        ), axis=0)
        official_source_id = np.concatenate((train, valid, test)).astype(np.int64)
        official_split_id = np.concatenate((
            np.zeros(len(train) + len(valid), dtype=np.int64),
            np.ones(len(test), dtype=np.int64),
        ))
        counts = (len(train), len(valid), len(test))
        identity = hashlib.sha256()
        identity.update(X.tobytes())
        identity.update(y.tobytes())
        identity.update(official_source_id.tobytes())
        identity.update(str(parts.manifest).encode())
        metadata = {
            "architecture_id": "v01-tiny-conv-frozen-seed7129",
            "pretraining": "none; frozen random CNN (separate control, not pretrained)",
            "normalization": "input raw uint8 / 255",
            "raw_source_sha256": parts.manifest["train_raw_sha256"],
            "raw_test_sha256": parts.manifest["test_raw_sha256"],
            "original_train_indices_sha256": hashlib.sha256(train.tobytes()).hexdigest(),
            "original_valid_indices_sha256": hashlib.sha256(valid.tobytes()).hexdigest(),
            "original_test_indices_sha256": hashlib.sha256(test.tobytes()).hexdigest(),
            "split_group_sizes": list(counts),
            "source": parts.manifest["source"],
            "revision": parts.manifest["revision"],
        }
        return PreparedTaskData(
            dataset_id=identity.hexdigest()[:20], name=ref.suite,
            target_name="class", X=X, y=y,
            feature_schema=None, content_sha256=identity.hexdigest(),
            dataset_metadata=metadata,
            task_kind="classification", task_adapter=ClassificationTask(),
            task_family="vision", task_variant=ref.suite,
            split_protocol="official train with stratified architecture validation; official test isolated",
            context={"source_index": official_source_id, "official_test_group": official_split_id},
        )

    def list_splits(self, ref: DatasetTaskRef, data: PreparedTaskData, settings: Any) -> list[SplitSpec]:
        if data.task_family != "vision":
            raise ValueError("not a vision task")
        if abs(float(settings.validation_fraction) - 0.2) > 1e-12:
            raise ValueError("vision v01 provider currently requires validation_fraction=0.2")
        n_train, n_valid, n_test = data.dataset_metadata["split_group_sizes"]
        train = tuple(range(n_train))
        valid = tuple(range(n_train, n_train + n_valid))
        test = tuple(range(n_train + n_valid, n_train + n_valid + n_test))
        return [SplitSpec(0, 0, 0, train, valid, test, _sha_indices(train, valid, test))]


class VisionModelAdapter:
    """V01 routes through the native ADP controllers, not a parallel search."""

    name = "vision_adp"

    def enumerate_routes(self, generic_profiles=("faithful", "corrected"), settings=None) -> list[ModelRoute]:
        if settings is None or "vision" not in settings.tasks:
            return []
        if not generic_profiles or set(generic_profiles) - {"faithful", "corrected"}:
            raise ValueError("unsupported generic profile")
        routes = []
        for model_id, config in MODEL_REGISTRY.items():
            if model_id == "MLP-Fixed":
                routes.append(ModelRoute(
                    model_id, label="V01:MLP-Fixed",
                    fixed_grid=((settings.width_to_depth_width,),), suite_group="vision",
                    init_width=settings.width_to_depth_width, init_depth=1,
                ))
                continue
            profiles = generic_profiles if config.generic else (None,)
            for profile in profiles:
                label = f"V01:{model_id}" + (f"@{profile}" if profile else "")
                routes.append(ModelRoute(
                    model_id, label=label, generic_profile=profile,
                    suite_group="vision",
                    init_width=settings.width_to_depth_width,
                    init_depth=settings.width_to_depth_depth,
                ))
        return routes

    @staticmethod
    def _frozen_encoder(channels: int, device: str) -> nn.Module:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7129)
            module = nn.Sequential(
                nn.Conv2d(channels, 8, kernel_size=3, padding=1),
                nn.BatchNorm2d(8),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            )
        return module.to(device).eval().requires_grad_(False)

    def fit_predict(
        self,
        route: ModelRoute,
        *,
        data: PreparedTaskData,
        split: SplitSpec,
        seed: int,
        settings: SearchSettings,
        checkpoint_path: str | None = None,
        progress_callback: Callable[[dict[str, object]], None] | None = None,
        max_model_tensor_payload_bytes: int | None = None,
    ) -> dict[str, Any]:
        if max_model_tensor_payload_bytes is not None:
            raise ValueError(
                "V01 original tabular-head search does not implement a "
                "per-candidate visual memory admission cap; disable the cap "
                "or use a native inner-FFN V02-V11 route"
            )
        if data.task_family != "vision" or route.suite_group != "vision":
            raise ValueError("vision adapter requires a vision-only route and dataset")
        if route.model_id not in MODEL_REGISTRY:
            raise ValueError("unknown native ADP method")
        def take(rows):
            values = np.asarray(data.X[np.asarray(rows, dtype=np.int64)], dtype=np.float32)
            return values / 255.0
        # Do not even materialize held-out test rows until after fit/selection.
        train_x, valid_x = take(split.train_indices), take(split.validation_indices)
        train_y = np.asarray(data.y[list(split.train_indices)])
        valid_y = np.asarray(data.y[list(split.validation_indices)])
        actual_settings = SearchSettings(**{
            **settings.as_dict(),
            "seed": int(seed),
            "init_width": route.init_width or settings.init_width,
            "init_depth": route.init_depth or settings.init_depth,
        })
        encoder = self._frozen_encoder(int(train_x.shape[1]), actual_settings.device)
        manifest = {
            "dataset_id": data.dataset_id,
            "content_sha256": data.content_sha256,
            "dataset_metadata": dict(data.dataset_metadata),
            "split_sha256": split.split_sha256,
            "source_train_indices": np.asarray(data.context["source_index"])[list(split.train_indices)].tolist(),
            "source_validation_indices": np.asarray(data.context["source_index"])[list(split.validation_indices)].tolist(),
            "source_test_indices": np.asarray(data.context["source_index"])[list(split.test_indices)].tolist(),
            "preprocessing": "raw uint8 / 255",
        }
        estimator = VisualADPEstimator(
            encoder, encoder_id="v01-tiny-conv", weights_id="frozen-seed7129-random",
            dataset_manifest=manifest, model_id=route.model_id,
            task=ClassificationTask(), settings=actual_settings,
            generic_profile=route.generic_profile or "faithful",
            pool="vector", expected_resolution=tuple(train_x.shape[-2:]),
            fixed_grid=route.fixed_grid,
        )
        start = time.perf_counter()
        fit_resources_before = visual_process_resource_snapshot(actual_settings.device)
        estimator.fit(train_x, train_y, validation_data=(valid_x, valid_y),
                      checkpoint_path=checkpoint_path,
                      progress_callback=progress_callback)
        fit_resources = visual_fit_resource_window(
            fit_resources_before, visual_process_resource_snapshot(actual_settings.device))
        duration = time.perf_counter() - start
        # Architecture search, early stopping and candidate rollback are now
        # complete; the official held-out split can first be accessed here.
        test_x = take(split.test_indices)
        test_y = np.asarray(data.y[list(split.test_indices)])
        task = estimator.head.task
        valid_pred = estimator.predict(valid_x)
        valid_prob = estimator.predict_proba(valid_x)
        test_pred = estimator.predict(test_x)
        test_prob = estimator.predict_proba(test_x)
        valid_outputs = estimator.head._outputs(estimator.features(valid_x))
        valid_targets = task.encode_targets(valid_y, device=valid_outputs.device)
        valid_loss = task.validation_score(valid_outputs, valid_targets)
        artifact = None
        if checkpoint_path is not None:
            artifact = str(estimator_model_path(checkpoint_path))
            estimator.save(artifact)
        return {
            "fit_seconds": duration, "fit_process_resources": fit_resources,
            "history_entries": len(estimator.head.history_),
            "selected_architecture": list(estimator.head.model_.hidden_widths),
            "validation_selection_score": float(valid_loss),
            "validation_metrics": {
                **task.evaluation_metrics(valid_y, valid_pred, valid_prob),
                **visual_calibration_metrics(task, valid_y, valid_prob),
            },
            "test_metrics": {
                **task.evaluation_metrics(test_y, test_pred, test_prob),
                **visual_calibration_metrics(task, test_y, test_prob),
            },
            "task_family": "vision", "task_variant": data.task_variant,
            "split_protocol": data.split_protocol,
            "primary_metric": task.primary_metric,
            "metric_directions": {
                **task.metric_directions,
                "top_label_ece_10": "min",
                "multiclass_brier": "min",
            },
            "artifact_path": artifact,
            "encoder_sha256": estimator.encoder_sha256,
            "parameter_accounting": visual_parameter_accounting(
                nn.ModuleDict({"encoder": estimator.encoder, "head": estimator.head.model_}),
                {"head": estimator.head.model_},
            ),
            "model_memory_accounting": visual_model_tensor_payload(
                nn.ModuleDict({"encoder": estimator.encoder, "head": estimator.head.model_}),
            ),
            "inference_compute": visual_linear_conv_macs(
                nn.Sequential(estimator.encoder, estimator.head.model_),
                torch.as_tensor(valid_x[:1], dtype=torch.float32,
                                device=actual_settings.device),
            ),
            "growth_site": "head",
            "architecture_id": "v01-tiny-conv-frozen-random-control",
        }


class VisionInnerModelAdapter:
    """Opt-in V02 inner residual MLP, scoped to five verified policies.

    The full image composite is optimized; unlike V01 no embedding cache
    crosses the local site. Unsupported ADP controllers are not scheduled.
    """

    name = "vision_inner"
    family = "V02"

    def enumerate_routes(self, generic_profiles=("faithful", "corrected"), settings=None) -> list[ModelRoute]:
        if settings is None or "vision" not in settings.tasks:
            return []
        routes: list[ModelRoute] = []
        if not generic_profiles or set(generic_profiles) - {"faithful", "corrected"}:
            raise ValueError("V02 generic profiles must be faithful or corrected")
        for model_id in sorted(SUPPORTED_V02_METHODS):
            if model_id == "MLP-Fixed":
                routes.append(ModelRoute(
                    model_id, label=f"{self.family}:MLP-Fixed",
                    fixed_grid=((settings.width_to_depth_width,),),
                    suite_group="vision", init_width=settings.width_to_depth_width,
                    init_depth=1,
                ))
            else:
                profiles = generic_profiles if MODEL_REGISTRY[model_id].generic else (None,)
                for profile in profiles:
                    routes.append(ModelRoute(
                        model_id,
                        label=self.family + ":" + model_id + (f"@{profile}" if profile else ""),
                        suite_group="vision", generic_profile=profile,
                        init_width=settings.width_to_depth_width,
                        init_depth=settings.width_to_depth_depth,
                    ))
        return routes

    def fit_predict(
        self, route: ModelRoute, *, data: PreparedTaskData, split: SplitSpec,
        seed: int, settings: SearchSettings,
        checkpoint_path: str | None = None,
        progress_callback: Callable[[dict[str, object]], None] | None = None,
        max_model_tensor_payload_bytes: int | None = None,
        track_training_forward_macs: bool = False,
    ) -> dict[str, Any]:
        if data.task_family != "vision" or route.suite_group != "vision":
            raise ValueError("V02 adapter requires a vision-only dataset and route")
        if route.model_id not in SUPPORTED_V02_METHODS or not route.route_label.startswith(self.family + ":"):
            raise ValueError("V02 adapter received a non-V02 or unsupported controller route")

        def take(rows: tuple[int, ...]) -> np.ndarray:
            return np.asarray(data.X[np.asarray(rows, dtype=np.int64)], dtype=np.float32) / 255.0

        # Keep the held-out split unmaterialized throughout all candidate
        # training, validation comparisons and global-best restoration.
        train_x, valid_x = take(split.train_indices), take(split.validation_indices)
        train_y = np.asarray(data.y[list(split.train_indices)])
        valid_y = np.asarray(data.y[list(split.validation_indices)])
        actual = SearchSettings(**{
            **settings.as_dict(),
            "seed": int(seed),
            "init_width": route.init_width or settings.init_width,
            "init_depth": route.init_depth or settings.init_depth,
        })
        depth_selection = None
        if self.family == "CNNFCN":
            classes = int(np.unique(train_y).size)
            depth_selection = select_cnn_depth(
                input_channels=int(train_x.shape[1]), classes=classes,
                image_height=int(train_x.shape[2]), image_width=int(train_x.shape[3]),
                train_x=train_x, train_y=train_y, valid_x=valid_x, valid_y=valid_y,
                settings=actual,
                cache_dir=os.environ.get("SIMPLE_ADP_CNN_DEPTH_CACHE", "data/cnn_depth_cache"),
            )
            spec = CNNFCNSpec(
                input_channels=int(train_x.shape[1]), classes=classes,
                image_height=int(train_x.shape[2]), image_width=int(train_x.shape[3]),
                conv_layers=int(depth_selection["selected_conv_layers"]),
            )
        elif self.family == "V02":
            spec = ResidualAdapterSpec(
                input_channels=int(train_x.shape[1]), backbone_channels=4, local_dim=4,
                classes=int(np.unique(train_y).size),
                image_height=int(train_x.shape[2]), image_width=int(train_x.shape[3]),
                site_id="adapter:block1", fixed_seed=17,
            )
        elif self.family in {"V03", "V04", "V05", "V06a", "V06b", "V10", "V11"}:
            patch = (4 if train_x.shape[2] % 4 == 0 and train_x.shape[3] % 4 == 0
                     else 2)
            spec = NativeFFNSpec(
                architecture_id=self.family,
                input_channels=int(train_x.shape[1]), local_dim=4,
                classes=int(np.unique(train_y).size),
                image_height=int(train_x.shape[2]), image_width=int(train_x.shape[3]),
                patch_size=patch, attention_heads=2, fixed_seed=23,
                site_id={"V03": "ffn:block0", "V04": "channel:stage0.block0",
                         "V05": "channel:poolformer.block0",
                         "V06a": "channel:s2.block0",
                         "V06b": "channel:axial.block0",
                         "V10": "channel:resmlp.block0",
                         "V11": "channel:gfnet.block0"}[self.family],
            )
        elif self.family in {"V07-token", "V07-channel", "V07-both"}:
            site = {"V07-token": "token:block0", "V07-channel": "channel:block0",
                    "V07-both": "both:block0"}[self.family]
            patch = (4 if train_x.shape[2] % 4 == 0 and train_x.shape[3] % 4 == 0
                     else 2)
            spec = MixerSpec(
                input_channels=int(train_x.shape[1]), local_dim=4,
                classes=int(np.unique(train_y).size),
                image_height=int(train_x.shape[2]), image_width=int(train_x.shape[3]),
                patch_size=patch, fixed_seed=37, site_id=site, fixed_other_width=6,
            )
        elif self.family in {"V08-early", "V08-middle", "V08-late"}:
            site = "adapter:" + self.family.split("-")[1]
            spec = MultistageSpec(
                input_channels=int(train_x.shape[1]), backbone_channels=4,
                classes=int(np.unique(train_y).size),
                image_height=int(train_x.shape[2]), image_width=int(train_x.shape[3]),
                site_id=site, fixed_seed=41, fixed_other_width=6,
            )
        elif self.family == "V08-schedule":
            spec = ScheduledMultistageSpec(
                input_channels=int(train_x.shape[1]), backbone_channels=4,
                classes=int(np.unique(train_y).size),
                image_height=int(train_x.shape[2]), image_width=int(train_x.shape[3]),
                fixed_seed=43,
            )
        elif self.family in {"V09-bank0", "V09-bank1", "V09-bank2"}:
            member = int(self.family.rsplit("bank", 1)[1])
            spec = BankSpec(
                input_channels=int(train_x.shape[1]), backbone_channels=4,
                local_dim=4, classes=int(np.unique(train_y).size),
                image_height=int(train_x.shape[2]), image_width=int(train_x.shape[3]),
                bank_size=3, fixed_other_width=5, fixed_seed=47,
                site_id=f"bank:{member}",
            )
        else:
            raise ValueError("unknown native image FFN architecture family")
        architecture_label = {
            "CNNFCN": ("CNNFCN:trainable-cnn"
                       + str(getattr(spec, "conv_layers", 0)) + "-fcn"),
            "V02": "V02:toy-frozen-residual-adapter",
            "V03": "V03:tiny-vit-ffn-frozen-random",
            "V04": "V04:tiny-convnext-ffn-frozen-random",
            "V05": "V05:tiny-poolformer-ffn-frozen-random",
            "V06a": "V06a:tiny-s2shift-ffn-frozen-random",
            "V06b": "V06b:tiny-axialshift-ffn-frozen-random",
            "V10": "V10:tiny-resmlp-channel-ffn-frozen-random",
            "V11": "V11:tiny-gfnet-fourier-channel-ffn-frozen-random",
            "V08-early": "V08:tiny-3stage-residual-adapter-early",
            "V08-middle": "V08:tiny-3stage-residual-adapter-middle",
            "V08-late": "V08:tiny-3stage-residual-adapter-late",
            "V08-schedule": "V08:tiny-3stage-predeclared-rr-sites",
            "V09-bank0": "V09:tiny-frozen-hard-router-bank0",
            "V09-bank1": "V09:tiny-frozen-hard-router-bank1",
            "V09-bank2": "V09:tiny-frozen-hard-router-bank2",
            "V07-token": "V07:tiny-mlp-mixer-token-site",
            "V07-channel": "V07:tiny-mlp-mixer-channel-site",
            "V07-both": "V07:tiny-mlp-mixer-synchronous-both-sites",
        }[self.family]
        search = VisualResidualSearch(
            route.model_id, spec, settings=actual, fixed_grid=route.fixed_grid,
            generic_profile=route.generic_profile or "faithful",
            max_model_tensor_payload_bytes=max_model_tensor_payload_bytes,
            track_training_forward_macs=track_training_forward_macs,
        )
        started = time.perf_counter()
        fit_resources_before = visual_process_resource_snapshot(actual.device)
        search.fit(train_x, train_y, validation_data=(valid_x, valid_y),
                   checkpoint_path=checkpoint_path, progress_callback=progress_callback)
        fit_resources = visual_fit_resource_window(
            fit_resources_before, visual_process_resource_snapshot(actual.device))
        elapsed = time.perf_counter() - started
        # The selected model is fixed before official test images or labels
        # become visible to the coordinator's model adapter.
        test_x = take(split.test_indices)
        test_y = np.asarray(data.y[list(split.test_indices)])
        task = search.task
        valid_preds, valid_probs = search.predict(valid_x), search.predict_proba(valid_x)
        test_preds, test_probs = search.predict(test_x), search.predict_proba(test_x)
        output = search.model_(torch.as_tensor(valid_x, dtype=torch.float32, device=actual.device))
        valid_loss = task.validation_score(output, task.encode_targets(valid_y, device=output.device))
        artifact = None
        if checkpoint_path is not None:
            from ..checkpoint import CheckpointStore
            artifact = str(estimator_model_path(checkpoint_path))
            # Export a separately signed immutable best-only inference bundle,
            # not a duplicate of the mutable full-search resume checkpoint.
            CheckpointStore(artifact).save({
                "format": f"visual-{self.family.lower()}-inference-v1",
                "model_id": route.model_id,
                "architecture_id": architecture_label,
                "growth_site": spec.site_id,
                "split_sha256": split.split_sha256,
                "task": task.state_dict(),
                "best_snapshot": search.model_.snapshot(cursor=search.model_._width_cursor),
                "history": search.history_,
                "best_score": search.result_.score,
            }, signature=str(data.content_sha256) + ":" + str(split.split_sha256) + ":" + str(seed))
        return {
            "fit_seconds": elapsed, "fit_process_resources": fit_resources,
            "history_entries": len(search.history_),
            "training_budget": dict(search.search_state_["training_budget"]),
            **({
                "training_forward_compute": dict(search.search_state_["training_forward_compute"]),
                "trained_forward_mac_trace": list(search.search_state_["trained_forward_mac_trace"]),
                "trained_forward_mac_trace_complete": bool(
                    search.search_state_["trained_forward_mac_trace_complete"]),
            } if track_training_forward_macs else {}),
            "trained_model_memory_trace": list(
                search.search_state_.get("trained_model_memory_trace", [])),
            "trained_model_memory_trace_complete": bool(
                search.search_state_.get("trained_model_memory_trace_complete", False)),
            "selected_architecture": list(search.model_.hidden_widths),
            "validation_selection_score": float(valid_loss),
            "validation_metrics": {
                **task.evaluation_metrics(valid_y, valid_preds, valid_probs),
                **visual_calibration_metrics(task, valid_y, valid_probs),
            },
            "test_metrics": {
                **task.evaluation_metrics(test_y, test_preds, test_probs),
                **visual_calibration_metrics(task, test_y, test_probs),
            },
            "task_family": "vision", "task_variant": data.task_variant,
            "split_protocol": data.split_protocol,
            "primary_metric": task.primary_metric,
            "metric_directions": {
                **task.metric_directions,
                "top_label_ece_10": "min",
                "multiclass_brier": "min",
            },
            "artifact_path": artifact,
            "growth_site": spec.site_id,
            "architecture_id": architecture_label,
            **({"cnn_depth_selection": depth_selection} if depth_selection else {}),
            "frozen_sha256": search.model_.frozen_state_sha256(),
            "parameter_accounting": visual_parameter_accounting(
                search.model_, search.model_.growth_targets,
            ),
            "model_memory_accounting": visual_model_tensor_payload(search.model_),
            "memory_admission_rejections": list(
                search.search_state_.get("memory_admission_rejections", [])),
            "model_tensor_payload_cap_bytes": search.max_model_tensor_payload_bytes,
            "inference_compute": visual_linear_conv_macs(
                search.model_,
                torch.as_tensor(valid_x[:1], dtype=torch.float32, device=actual.device),
            ),
            "expansion_criterion": actual.expansion_criterion,
            **({
                "site_schedule_trace": [
                    {"stage": entry["stage"], "site": entry["site"],
                     "architecture": entry["architecture"]}
                    for entry in search.history_
                ],
                "site_schedule_kind": "predeclared-early-middle-late-rr-v1",
            } if isinstance(spec, ScheduledMultistageSpec) else {}),
            **({
                "router_histogram_train": search.model_.routing_histogram(
                    torch.as_tensor(train_x, dtype=torch.float32, device=actual.device)),
                "router_histogram_test": search.model_.routing_histogram(
                    torch.as_tensor(test_x, dtype=torch.float32, device=actual.device)),
                "router_kind": "hard-argmax-cosine-v1",
            } if isinstance(search.model_, VisualAdapterBank) else {}),
        }



class VisionNativeFFNModelAdapter(VisionInnerModelAdapter):
    """Opt-in V03/V04/V05 genuine internal FFN runner with source method parity.

    V03, V04 and V05 are separate identities and adapters; they do not pretend to
    have pretrained torchvision weights. Validation/test isolation, paired
    variance routes, signatures and worker checkpointing match V02.
    """

    def __init__(self, family: str):
        if family not in {"V03", "V04", "V05", "V06a", "V06b", "V10", "V11"}:
            raise ValueError("unsupported native FFN runner family")
        self.family = family
        self.name = "vision_" + family.lower()



class VisionMixerModelAdapter(VisionInnerModelAdapter):
    """V07 explicit token-only/channel-only or synchronous-both ablations.

    The other MLP is a frozen real Mixer block, not an embedding cache.
    Three route families keep distinct job identities and matched criterion
    pairs. The both scope synchronously proposes both local FFNs at every
    candidate; this is a labeled noncanonical site-selection ablation.
    """

    def __init__(self, site: str):
        if site not in {"token", "channel", "both"}:
            raise ValueError("V07 runner site must be token, channel or both")
        self.family = "V07-" + site
        self.name = "vision_v07_" + site



class VisionMultistageModelAdapter(VisionInnerModelAdapter):
    """V08 fixed early/middle/late single-site controlled experiments.

    No adaptive site-selection or parallel multistage growth is claimed. Each
    scope has separate signed job and paired variance identities.
    """

    def __init__(self, site: str):
        if site not in {"early", "middle", "late"}:
            raise ValueError("V08 stage must be early, middle or late")
        self.family = "V08-" + site
        self.name = "vision_v08_" + site



class VisionAdapterBankModelAdapter(VisionInnerModelAdapter):
    """V09 fixed hard-router bank, one selected eligible member per job.

    Three fixed bank members share exactly the same frozen router; identity,
    routed sample counts and the target member are exported for audit.
    """

    def __init__(self, member: int):
        if not isinstance(member, int) or member not in {0, 1, 2}:
            raise ValueError("V09 runner requires one existing bank member 0/1/2")
        self.family = f"V09-bank{member}"
        self.name = f"vision_v09_bank{member}"



class VisionMultistageScheduleAdapter(VisionInnerModelAdapter):
    """V08 explicit early/middle/late round-robin site-policy ablation.

    Within each site source ADP policy stays unchanged. Each candidate rotates
    site according to saved successful proposal index, without any learned
    router or validation-based site selection.
    """

    family = "V08-schedule"
    name = "vision_v08_schedule"



class VisionCNNFCNModelAdapter(VisionInnerModelAdapter):
    """Trainable CNN(1-5) -> FCN; every native ADP method grows the FCN only.

    Separate identity from V01-V11. CNN depth is selected once per data/split
    on validation loss and reused by all methods.
    """

    family = "CNNFCN"
    name = "vision_cnn_fcn"
