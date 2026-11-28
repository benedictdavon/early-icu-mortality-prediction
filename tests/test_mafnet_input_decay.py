from __future__ import annotations

import math

import pytest
import torch

from models.mafnet import MAFNet, MissingnessAwareTemporalEncoder
from training.train_mafnet import (
    load_pretrained_temporal_modules,
    save_temporal_pretraining_checkpoint,
)

N_CHANNELS = 3
N_STEPS = 4


def _encoder(**kwargs) -> MissingnessAwareTemporalEncoder:
    torch.manual_seed(11)
    options = {
        "n_channels": N_CHANNELS,
        "hidden_dim": 16,
        "n_time_steps": N_STEPS,
        "n_heads": 4,
        "transformer_ff_dim": 32,
        "use_transformer": False,
    }
    options.update(kwargs)
    return MissingnessAwareTemporalEncoder(**options)


def _observed_then_missing_inputs():
    """Step 0 observed for every channel, then steps 1-3 missing with growing normalized deltas."""
    x = torch.full((1, N_STEPS, N_CHANNELS), 1.5)
    mask = torch.zeros(1, N_STEPS, N_CHANNELS)
    mask[:, 0, :] = 1.0
    x = x * mask
    delta = torch.zeros(1, N_STEPS, N_CHANNELS)
    delta[:, 1:, :] = torch.tensor([0.1147, 0.2231, 0.3562]).view(1, 3, 1)
    count = torch.ones(1, N_STEPS, N_CHANNELS)
    return x, mask, delta, count


def test_input_decay_rate_gets_nonzero_gradient_and_changes_after_step():
    encoder = _encoder()
    encoder.eval()
    x, mask, delta, count = _observed_then_missing_inputs()

    output = encoder(x, mask, delta, count)
    loss = output["patient_embedding"].sum()
    loss.backward()

    grad = encoder.input_decay_raw_rate.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert grad.abs().sum().item() > 0.0

    rate_before = torch.nn.functional.softplus(encoder.input_decay_raw_rate).detach().clone()
    optimizer = torch.optim.SGD(encoder.parameters(), lr=0.5)
    optimizer.step()
    rate_after = torch.nn.functional.softplus(encoder.input_decay_raw_rate).detach()

    assert not torch.equal(rate_before, rate_after)


def test_input_decay_gamma_is_one_at_zero_delta_and_decreases_with_delta():
    encoder = _encoder()
    deltas = torch.tensor([0.0, 0.1147, 0.2231, 0.3562, 1.0]).unsqueeze(-1).expand(-1, N_CHANNELS)

    gamma = encoder.input_decay_gamma(deltas)

    assert torch.equal(gamma[0], torch.ones(N_CHANNELS))
    assert torch.all(gamma[1:] < gamma[:-1])
    assert torch.all(gamma > 0.0)
    # Initial rate is 1.0 on the normalized scale: gamma at the 6-hour clip is exp(-1).
    assert torch.allclose(gamma[-1], torch.full((N_CHANNELS,), math.exp(-1.0)), atol=1e-6)


def test_no_decay_ablation_ignores_input_decay_parameter():
    encoder = _encoder(use_decay=False)
    encoder.eval()
    x, mask, delta, count = _observed_then_missing_inputs()

    with torch.no_grad():
        before = encoder(x, mask, delta, count)["patient_embedding"].clone()
        encoder.input_decay_raw_rate.fill_(5.0)
        after = encoder(x, mask, delta, count)["patient_embedding"]

    assert torch.equal(before, after)

    # Control: with decay enabled, the same parameter change does alter the output.
    decaying = _encoder(use_decay=True)
    decaying.eval()
    with torch.no_grad():
        baseline = decaying(x, mask, delta, count)["patient_embedding"].clone()
        decaying.input_decay_raw_rate.fill_(5.0)
        changed = decaying(x, mask, delta, count)["patient_embedding"]
    assert not torch.allclose(baseline, changed)


def _legacy_encoder_state(encoder: MissingnessAwareTemporalEncoder) -> dict:
    state = encoder.state_dict()
    raw = state.pop("input_decay_raw_rate")
    state["input_decay_w"] = torch.zeros_like(raw)
    state["input_decay_b"] = torch.zeros_like(raw)
    return state


def test_legacy_input_decay_state_dict_fails_clearly_even_when_not_strict():
    encoder = _encoder()
    legacy_state = _legacy_encoder_state(encoder)

    with pytest.raises(RuntimeError, match="Retrain the model from scratch"):
        _encoder().load_state_dict(legacy_state)
    with pytest.raises(RuntimeError, match="Retrain the model from scratch"):
        _encoder().load_state_dict(legacy_state, strict=False)


def test_legacy_checkpoint_rejected_by_pretrained_loader(tmp_path):
    model = MAFNet(
        n_temporal_channels=N_CHANNELS,
        n_static_features=5,
        n_aggregate_features=7,
        hidden_dim=16,
        n_time_steps=N_STEPS,
        n_heads=4,
        transformer_ff_dim=32,
        transformer_layers=0,
    )
    checkpoint_path = save_temporal_pretraining_checkpoint(model, tmp_path / "temporal.pt")

    checkpoint = torch.load(checkpoint_path, weights_only=True)
    checkpoint["temporal_encoder"] = _legacy_encoder_state(model.temporal_encoder)
    torch.save(checkpoint, checkpoint_path)

    fresh = MAFNet(
        n_temporal_channels=N_CHANNELS,
        n_static_features=5,
        n_aggregate_features=7,
        hidden_dim=16,
        n_time_steps=N_STEPS,
        n_heads=4,
        transformer_ff_dim=32,
        transformer_layers=0,
    )
    with pytest.raises(RuntimeError, match="Retrain the model from scratch"):
        load_pretrained_temporal_modules(fresh, checkpoint_path)


def test_legacy_full_model_state_dict_fails_clearly():
    model = _full_model()
    legacy_state = model.state_dict()
    raw = legacy_state.pop("temporal_encoder.input_decay_raw_rate")
    legacy_state["temporal_encoder.input_decay_w"] = torch.zeros_like(raw)
    legacy_state["temporal_encoder.input_decay_b"] = torch.zeros_like(raw)

    with pytest.raises(RuntimeError, match="Retrain the model from scratch"):
        _full_model().load_state_dict(legacy_state)
    with pytest.raises(RuntimeError, match="Retrain the model from scratch"):
        _full_model().load_state_dict(legacy_state, strict=False)


def _full_model() -> MAFNet:
    return MAFNet(
        n_temporal_channels=N_CHANNELS,
        n_static_features=5,
        n_aggregate_features=7,
        hidden_dim=16,
        n_time_steps=N_STEPS,
        n_heads=4,
        transformer_ff_dim=32,
        transformer_layers=0,
    )


def test_current_state_dict_round_trips():
    source = _encoder()
    target = _encoder()
    result = target.load_state_dict(source.state_dict())
    assert not result.missing_keys
    assert not result.unexpected_keys
