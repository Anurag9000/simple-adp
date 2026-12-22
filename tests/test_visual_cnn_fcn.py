"""Contracts for the additive CNN(1-5) -> FCN ADP family."""
import pytest
import torch

from simple_adp.config import SearchSettings
from simple_adp.registry import MODEL_REGISTRY
from simple_adp.runner.plugins import load_registries
from simple_adp.visual_cnn_fcn import CNNFCNSpec, ImageCNNFCN, select_cnn_depth
from simple_adp.visual_native_ffn import build_visual_composite, restore_visual_composite
from simple_adp.visual_search import VisualResidualSearch


def _data():
    generator = torch.Generator().manual_seed(0)
    x = torch.rand(32, 1, 8, 8, generator=generator)
    y = torch.arange(32) % 2
    x[y == 1] += 1.0
    return x[:24], y[:24].numpy(), x[24:], y[24:].numpy()


def test_family_is_opt_in(monkeypatch):
    monkeypatch.setenv("SIMPLE_ADP_ENABLE_VISION", "1")
    monkeypatch.delenv("SIMPLE_ADP_ENABLE_CNN_FCN", raising=False)
    assert "vision_cnn_fcn" not in load_registries()[1].adapters
    monkeypatch.setenv("SIMPLE_ADP_ENABLE_CNN_FCN", "1")
    assert "vision_cnn_fcn" in load_registries()[1].adapters


@pytest.mark.parametrize("layers", [1, 2, 3, 4, 5])
def test_growth_changes_only_fcn_and_snapshot_round_trips(layers):
    model = build_visual_composite(CNNFCNSpec(1, 2, 8, 8, layers), (4,)).eval()
    assert isinstance(model, ImageCNNFCN)
    grown = model.grow_width(site_id="cnnfcn:head", operator="all_layers",
                             increment=2, max_width=16)
    assert grown.hidden_widths == [6]
    for name, value in model.features.state_dict().items():
        assert torch.equal(value, grown.features.state_dict()[name])
    assert all(p.requires_grad for p in grown.parameters())
    images = torch.rand(3, 1, 8, 8)
    restored = restore_visual_composite(grown.snapshot()).eval()
    grown.eval()
    assert torch.equal(grown(images), restored(images))


def test_depth_choice_is_shared_across_method_settings(tmp_path):
    train_x, train_y, valid_x, valid_y = _data()
    kwargs = dict(input_channels=1, classes=2, image_height=8, image_width=8,
                  train_x=train_x, train_y=train_y, valid_x=valid_x, valid_y=valid_y,
                  cache_dir=tmp_path)
    first = select_cnn_depth(settings=SearchSettings(max_epochs=1, seed=1), **kwargs)
    second = select_cnn_depth(settings=SearchSettings(max_epochs=1, seed=2, init_width=3), **kwargs)
    assert first == second
    assert first["selected_conv_layers"] in range(1, 6)
    assert len(list(tmp_path.glob("*.json"))) == 1


@pytest.mark.parametrize("model_id", sorted(MODEL_REGISTRY))
def test_every_registered_method_runs_on_cnn_fcn(model_id):
    train_x, train_y, valid_x, valid_y = _data()
    search = VisualResidualSearch(
        model_id, CNNFCNSpec(1, 2, 8, 8, 2),
        settings=SearchSettings(init_width=2, init_depth=1, max_epochs=1,
                                max_candidates=1, batch_size=8),
        fixed_grid=((2,),) if model_id == "MLP-Fixed" else None,
    )
    search.fit(train_x, train_y, validation_data=(valid_x, valid_y))
    assert search.predict(valid_x).shape == (8,)


def test_five_layer_model_trains_on_a_single_sample_batch():
    from simple_adp.visual_cnn_fcn import CNNFCNSpec, ImageCNNFCN

    model = ImageCNNFCN(CNNFCNSpec(1, 2, 28, 28, 5)).train()
    model(torch.rand(1, 1, 28, 28)).sum().backward()
