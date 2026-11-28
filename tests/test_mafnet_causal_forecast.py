from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from models.mafnet import MAFNet
from training.losses import (
    compute_mafnet_loss,
    compute_pretraining_loss,
    corrupt_observed_values,
)

N_STEPS = 24
N_CHANNELS = 5
HIDDEN = 16
TEMPORAL_FIELDS = ("x_temporal", "mask_temporal", "delta_temporal", "count_temporal")


def _model(**kwargs) -> MAFNet:
    torch.manual_seed(3)
    model = MAFNet(
        n_temporal_channels=N_CHANNELS,
        n_static_features=3,
        n_aggregate_features=4,
        hidden_dim=HIDDEN,
        n_time_steps=N_STEPS,
        n_heads=4,
        transformer_ff_dim=32,
        **kwargs,
    )
    return model.eval()


def _inputs(seed: int = 5, batch_size: int = 3) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    shape = (batch_size, N_STEPS, N_CHANNELS)
    mask = (torch.rand(shape, generator=gen) > 0.5).float()
    return {
        "x_temporal": torch.randn(shape, generator=gen) * mask,
        "mask_temporal": mask,
        "delta_temporal": torch.rand(shape, generator=gen),
        "count_temporal": torch.rand(shape, generator=gen) * 3.0 * mask,
        "x_static": torch.randn(batch_size, 3, generator=gen),
        "x_aggregate": torch.randn(batch_size, 4, generator=gen),
    }


def _perturb_after(
    inputs: dict[str, torch.Tensor],
    t: int,
    fields: tuple[str, ...] = TEMPORAL_FIELDS,
    seed: int = 99,
) -> dict[str, torch.Tensor]:
    """Return a copy with the chosen temporal fields replaced at every bin after t."""
    gen = torch.Generator().manual_seed(seed)
    perturbed = {name: value.clone() for name, value in inputs.items()}
    shape = (inputs["x_temporal"].shape[0], N_STEPS - t - 1, N_CHANNELS)
    new_mask = (torch.rand(shape, generator=gen) > 0.5).float()
    new_values = {
        "mask_temporal": new_mask,
        "x_temporal": torch.randn(shape, generator=gen) * new_mask,
        "delta_temporal": torch.rand(shape, generator=gen),
        "count_temporal": torch.rand(shape, generator=gen) * 3.0 * new_mask,
    }
    for name in fields:
        perturbed[name][:, t + 1 :, :] = new_values[name]
    return perturbed


def _forward(model: MAFNet, b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return model(
        b["x_temporal"],
        b["mask_temporal"],
        b["delta_temporal"],
        b["count_temporal"],
        b["x_static"],
        b["x_aggregate"],
    )


def _encode(model: MAFNet, b: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return model.temporal_encoder(
        b["x_temporal"],
        b["mask_temporal"],
        b["delta_temporal"],
        b["count_temporal"],
    )


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max())


def test_next_bin_forecast_shape_and_gru_input_alignment():
    model = _model()
    b = _inputs()
    with torch.no_grad():
        out = _forward(model, b)
        encoded = _encode(model, b)

    gru = encoded["gru_sequence_embedding"]
    assert gru.shape == (3, N_STEPS, HIDDEN)
    assert out["mask_next_logit"].shape == (3, N_STEPS - 1, N_CHANNELS)
    # The forecast head reads the GRU states, drops the last one, and nothing else.
    expected = model.measurement_forecast_head.head(gru[:, :-1, :])
    assert torch.allclose(out["mask_next_logit"], expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize("use_transformer", [True, False])
@pytest.mark.parametrize("t", [0, 11, N_STEPS - 2])
@pytest.mark.parametrize("field", [*TEMPORAL_FIELDS, "all"])
def test_next_bin_forecast_at_positions_up_to_t_ignores_later_bins(use_transformer, t, field):
    model = _model(use_transformer=use_transformer)
    base = _inputs()
    fields = TEMPORAL_FIELDS if field == "all" else (field,)
    changed = _perturb_after(base, t, fields=fields)
    with torch.no_grad():
        before = _forward(model, base)["mask_next_logit"]
        after = _forward(model, changed)["mask_next_logit"]

    # Position s predicts mask[s + 1] from the state after bin s, so positions 0..t may only
    # depend on bins 0..t. Positions after t must move, which guards against a dead forecast.
    assert torch.allclose(before[:, : t + 1], after[:, : t + 1], atol=1e-6, rtol=0)
    if t + 1 < before.shape[1]:
        assert _max_abs_diff(before[:, t + 1 :], after[:, t + 1 :]) > 1e-4


@pytest.mark.parametrize("t", [0, 11])
def test_gru_states_are_causal_while_transformer_output_sees_later_bins(t):
    model = _model()
    base = _inputs()
    changed = _perturb_after(base, t)
    with torch.no_grad():
        enc_before = _encode(model, base)
        enc_after = _encode(model, changed)
        out_before = _forward(model, base)
        out_after = _forward(model, changed)

    # Control: full-window attention lets bins <= t see later bins, so the Transformer output,
    # the reconstruction output and the mortality logit all change. This shows the test above
    # is sensitive to look-ahead.
    assert torch.allclose(
        enc_before["gru_sequence_embedding"][:, : t + 1],
        enc_after["gru_sequence_embedding"][:, : t + 1],
        atol=1e-6,
        rtol=0,
    )
    assert _max_abs_diff(
        enc_before["sequence_embedding"][:, : t + 1],
        enc_after["sequence_embedding"][:, : t + 1],
    ) > 1e-4
    assert _max_abs_diff(out_before["x_recon"][:, : t + 1], out_after["x_recon"][:, : t + 1]) > 1e-4
    assert _max_abs_diff(out_before["mortality_logit"], out_after["mortality_logit"]) > 1e-4


def test_old_forecast_wiring_would_fail_the_causality_check(monkeypatch):
    # Reproduce the previous wiring: feed the forecast head the Transformer output.
    model = _model()
    encoder = model.temporal_encoder
    original_forward = encoder.forward

    def forward_with_transformer_states(x, mask, delta, count):
        out = original_forward(x, mask, delta, count)
        out["gru_sequence_embedding"] = out["sequence_embedding"]
        return out

    monkeypatch.setattr(encoder, "forward", forward_with_transformer_states)

    t = 0
    base = _inputs()
    changed = _perturb_after(base, t)
    with torch.no_grad():
        before = _forward(model, base)["mask_next_logit"]
        after = _forward(model, changed)["mask_next_logit"]

    leak = _max_abs_diff(before[:, : t + 1], after[:, : t + 1])
    assert leak > 1e-4


def test_forecast_loss_gradients_reach_gru_but_not_transformer():
    model = _model()
    b = _inputs()
    out = _forward(model, b)
    loss = F.binary_cross_entropy_with_logits(
        out["mask_next_logit"],
        b["mask_temporal"][:, 1:, :],
    )
    loss.backward()

    encoder = model.temporal_encoder
    grad = encoder.gru_cell.weight_ih.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert float(grad.norm()) > 0.0
    for param in encoder.transformer.parameters():
        assert param.grad is None or float(param.grad.abs().sum()) == 0.0
    assert encoder.pos_emb.grad is None or float(encoder.pos_emb.grad.abs().sum()) == 0.0


def test_pretraining_and_supervised_losses_are_finite_and_reach_gru():
    model = _model()
    b = _inputs()
    gen = torch.Generator().manual_seed(17)
    x_corrupt, mask_corrupt, recon_target = corrupt_observed_values(
        b["x_temporal"],
        b["mask_temporal"],
        mask_rate=0.3,
        generator=gen,
    )
    out = model(
        x_corrupt,
        mask_corrupt,
        b["delta_temporal"],
        b["count_temporal"],
        b["x_static"],
        b["x_aggregate"],
    )
    # Target is mask[:, 1:, :], which lines up with the [B, T - 1, C] forecast.
    mask_next_target = b["mask_temporal"][:, 1:, :]
    y = torch.tensor([0.0, 1.0, 0.0])

    pretrain = compute_pretraining_loss(out, b["x_temporal"], mask_next_target, recon_target)
    supervised = compute_mafnet_loss(out, y, b["x_temporal"], mask_next_target, recon_target)

    for losses in (pretrain, supervised):
        assert torch.isfinite(losses["loss"])
        assert torch.isfinite(losses["mask_forecast_loss"])
        model.zero_grad(set_to_none=True)
        losses["loss"].backward(retain_graph=True)
        grad = model.temporal_encoder.gru_cell.weight_ih.grad
        assert grad is not None and float(grad.norm()) > 0.0
        assert torch.isfinite(grad).all()


def test_transformer_disabled_ablation_is_causal_and_keeps_shapes():
    model = _model(use_transformer=False, transformer_layers=0)
    b = _inputs()
    changed = _perturb_after(b, 5)
    with torch.no_grad():
        before = _forward(model, b)
        after = _forward(model, changed)
    assert before["mask_next_logit"].shape == (3, N_STEPS - 1, N_CHANNELS)
    assert before["x_recon"].shape == (3, N_STEPS, N_CHANNELS)
    assert torch.allclose(
        before["mask_next_logit"][:, :6],
        after["mask_next_logit"][:, :6],
        atol=1e-6,
        rtol=0,
    )
