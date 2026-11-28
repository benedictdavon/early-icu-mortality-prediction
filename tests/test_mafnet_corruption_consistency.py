from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from features.temporal_tensor_builder import (
    TemporalTensorNormalizer,
    build_15min_temporal_tensors,
)
from training.losses import (
    MAFNetLossConfig,
    TemporalTiming,
    corrupt_observed_values,
    corrupt_temporal_batch,
)
from training.train_mafnet import (
    mafnet_pretrain_step,
    mafnet_supervised_train_step,
    temporal_timing_from_bundle,
)


CHANNELS = ("heart_rate_last", "sbp_last")
COHORT = pd.DataFrame(
    {
        "stay_id": [1, 2],
        "intime": pd.to_datetime(["2026-01-01 00:00:00", "2026-01-01 00:00:00"]),
    }
)
# (stay_id, minutes after admission, variable, value). With 15-minute bins:
# stay 1 heart rate observed in bins 0, 2, 8; sbp in bin 1; stay 2 heart rate in bin 4.
ROWS = [
    (1, 10, "heart_rate", 80),
    (1, 40, "heart_rate", 92),
    (1, 20, "sbp", 110),
    (1, 120, "heart_rate", 88),
    (2, 60, "heart_rate", 75),
]
EXPECTED_TIMING = TemporalTiming(bin_hours=0.25, window_hours=6.0, delta_clip_hours=6.0)


def _events(rows) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "stay_id": [row[0] for row in rows],
            "event_time": [
                pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=row[1]) for row in rows
            ],
            "variable": [row[2] for row in rows],
            "valuenum": [float(row[3]) for row in rows],
        }
    )


def _bundle(rows=ROWS) -> dict:
    """Normalized bundle from the real builder and normalizer."""
    raw = build_15min_temporal_tensors(
        _events(rows),
        COHORT,
        channels=CHANNELS,
        window_hours=6.0,
        bin_minutes=15,
    )
    return TemporalTensorNormalizer().fit(
        raw["x_temporal"],
        raw["mask_temporal"],
    ).transform_bundle(raw)


def _tensors(bundle: dict) -> dict[str, torch.Tensor]:
    keys = ("x_temporal", "mask_temporal", "delta_temporal", "count_temporal")
    return {key: torch.as_tensor(bundle[key], dtype=torch.float32) for key in keys}


def _oracle_normalized_delta(mask: np.ndarray, x, count, timing: TemporalTiming) -> np.ndarray:
    """Independent loop recurrence over a mask, normalized by the real normalizer."""
    hours = np.zeros(mask.shape, dtype=np.float32)
    for stay in range(mask.shape[0]):
        for channel in range(mask.shape[2]):
            since_last = 0.0
            seen = False
            for bin_index in range(mask.shape[1]):
                if mask[stay, bin_index, channel] == 1:
                    since_last = 0.0
                    seen = True
                else:
                    since_last = since_last + timing.bin_hours if seen else timing.window_hours
                hours[stay, bin_index, channel] = since_last
    normalized = TemporalTensorNormalizer().fit(x, mask).transform_bundle(
        {
            "x_temporal": x,
            "mask_temporal": mask,
            "delta_temporal": hours,
            "count_temporal": count,
        },
        delta_clip_hours=timing.delta_clip_hours,
    )
    return normalized["delta_temporal"]


def _normalized_hours(hours: float, timing: TemporalTiming = EXPECTED_TIMING) -> float:
    return float(np.log1p(min(hours, timing.delta_clip_hours)) / np.log1p(timing.delta_clip_hours))


def _generator_hiding_only(tensors: dict, target: tuple, mask_rate: float) -> torch.Generator:
    """Return a seeded generator whose draw hides exactly the `target` observation."""
    for seed in range(1000):
        generator = torch.Generator().manual_seed(seed)
        hide = corrupt_observed_values(
            tensors["x_temporal"],
            tensors["mask_temporal"],
            mask_rate,
            generator=generator,
        )[2]
        if hide.sum() == 1 and hide[target] == 1:
            return torch.Generator().manual_seed(seed)
    raise AssertionError(f"no seed hides only {target}")


def test_hiding_every_observation_matches_a_bundle_with_nothing_observed():
    full = _tensors(_bundle())
    empty = _tensors(_bundle(rows=[]))

    x, mask, delta, count, target = corrupt_temporal_batch(
        full["x_temporal"],
        full["mask_temporal"],
        full["delta_temporal"],
        full["count_temporal"],
        EXPECTED_TIMING,
        mask_rate=1.0,
    )

    assert torch.count_nonzero(x) == 0
    assert torch.count_nonzero(mask) == 0
    assert torch.count_nonzero(count) == 0
    assert torch.equal(target, full["mask_temporal"])
    assert torch.allclose(delta, empty["delta_temporal"], atol=1e-6)
    assert torch.allclose(delta, torch.ones_like(delta), atol=1e-6)


def test_single_hidden_observation_zeroes_count_and_delta_keeps_growing():
    bundle = _bundle()
    tensors = _tensors(bundle)
    target = (0, 2, 0)  # stay 1, heart rate, bin 2; bin 0 is an earlier survivor
    generator = _generator_hiding_only(tensors, target, mask_rate=0.2)

    x, mask, delta, count, hide = corrupt_temporal_batch(
        tensors["x_temporal"],
        tensors["mask_temporal"],
        tensors["delta_temporal"],
        tensors["count_temporal"],
        temporal_timing_from_bundle(bundle),
        mask_rate=0.2,
        generator=generator,
    )

    assert hide.sum() == 1 and hide[target] == 1
    assert mask[target] == 0 and count[target] == 0 and x[target] == 0
    # The original batch reset delta after bin 2; the corrupted one must not.
    assert tensors["delta_temporal"][0, 3, 0].item() == pytest.approx(_normalized_hours(0.25), abs=1e-6)
    assert delta[0, 2, 0].item() == pytest.approx(_normalized_hours(0.5), abs=1e-6)
    assert delta[0, 3, 0].item() == pytest.approx(_normalized_hours(0.75), abs=1e-6)
    assert delta[0, 7, 0].item() == pytest.approx(_normalized_hours(1.75), abs=1e-6)
    # Bin 8 is still observed, so the gap resets there.
    assert delta[0, 8, 0].item() == 0.0


def test_hidden_first_observation_falls_back_to_window_not_growing_gap():
    bundle = _bundle()
    tensors = _tensors(bundle)
    target = (1, 4, 0)  # stay 2 has heart rate only in bin 4
    generator = _generator_hiding_only(tensors, target, mask_rate=0.2)

    _, _, delta, _, hide = corrupt_temporal_batch(
        tensors["x_temporal"],
        tensors["mask_temporal"],
        tensors["delta_temporal"],
        tensors["count_temporal"],
        temporal_timing_from_bundle(bundle),
        mask_rate=0.2,
        generator=generator,
    )

    assert hide.sum() == 1 and hide[target] == 1
    assert torch.allclose(delta[1, :, 0], torch.ones(24), atol=1e-6)
    assert tensors["delta_temporal"][1, 5, 0].item() == pytest.approx(_normalized_hours(0.25), abs=1e-6)


def test_mask_rate_zero_leaves_every_tensor_unchanged():
    tensors = _tensors(_bundle())

    x, mask, delta, count, target = corrupt_temporal_batch(
        tensors["x_temporal"],
        tensors["mask_temporal"],
        tensors["delta_temporal"],
        tensors["count_temporal"],
        EXPECTED_TIMING,
        mask_rate=0.0,
    )

    assert torch.equal(x, tensors["x_temporal"])
    assert torch.equal(mask, tensors["mask_temporal"])
    assert torch.equal(delta, tensors["delta_temporal"])
    assert torch.equal(count, tensors["count_temporal"])
    assert torch.count_nonzero(target) == 0


def test_unhidden_values_and_hidden_positions_follow_the_spec():
    tensors = _tensors(_bundle())

    x, mask, delta, count, hide = corrupt_temporal_batch(
        tensors["x_temporal"],
        tensors["mask_temporal"],
        tensors["delta_temporal"],
        tensors["count_temporal"],
        EXPECTED_TIMING,
        mask_rate=0.4,
        generator=torch.Generator().manual_seed(0),
    )

    hidden = hide.bool()
    assert hidden.any()
    assert (tensors["mask_temporal"].bool() & ~hidden).any()
    assert torch.equal(x[~hidden], tensors["x_temporal"][~hidden])
    assert torch.equal(mask[~hidden], tensors["mask_temporal"][~hidden])
    assert torch.equal(count[~hidden], tensors["count_temporal"][~hidden])
    assert torch.count_nonzero(x[hidden]) == 0
    assert torch.count_nonzero(mask[hidden]) == 0
    assert torch.count_nonzero(count[hidden]) == 0


def test_delta_matches_loop_oracle_on_corrupted_mask_everywhere():
    bundle = _bundle()
    tensors = _tensors(bundle)
    mask_np = bundle["mask_temporal"]
    # The batch itself must agree with the oracle before corruption.
    assert torch.allclose(
        tensors["delta_temporal"],
        torch.as_tensor(_oracle_normalized_delta(mask_np, bundle["x_temporal"], bundle["count_temporal"], EXPECTED_TIMING)),
        atol=1e-6,
    )

    x, mask, delta, count, hide = corrupt_temporal_batch(
        tensors["x_temporal"],
        tensors["mask_temporal"],
        tensors["delta_temporal"],
        tensors["count_temporal"],
        EXPECTED_TIMING,
        mask_rate=0.4,
        generator=torch.Generator().manual_seed(3),
    )

    expected = _oracle_normalized_delta(
        mask.numpy(),
        x.numpy(),
        count.numpy(),
        EXPECTED_TIMING,
    )
    assert hide.sum() > 0
    assert torch.allclose(delta, torch.as_tensor(expected), atol=1e-6)


def test_temporal_timing_reads_bundle_metadata_and_requires_it():
    bundle = _bundle()
    assert temporal_timing_from_bundle(bundle) == EXPECTED_TIMING

    del bundle["bin_minutes"]
    with pytest.raises(ValueError, match="bin_minutes"):
        temporal_timing_from_bundle(bundle)


class _SpyModel(torch.nn.Module):
    """Records the temporal inputs a train step passes to the model."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.zeros(()))
        self.received: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def forward(self, x_temporal, mask_temporal, delta_temporal, count_temporal, x_static, x_aggregate):
        self.received.append(
            (
                mask_temporal.detach().clone(),
                delta_temporal.detach().clone(),
                count_temporal.detach().clone(),
            )
        )
        batch_size = x_temporal.shape[0]
        return {
            "mortality_logit": self.scale + torch.zeros(batch_size),
            "x_recon": self.scale + torch.zeros_like(x_temporal),
            "mask_next_logit": self.scale + torch.zeros_like(mask_temporal[:, 1:, :]),
        }


@pytest.mark.parametrize("step", ["supervised", "pretrain"])
def test_train_steps_pass_corrupted_delta_and_count_to_model(step):
    bundle = _bundle()
    tensors = _tensors(bundle)
    batch = {
        **tensors,
        "x_static": torch.zeros((2, 1)),
        "x_aggregate": torch.zeros((2, 1)),
        "y": torch.tensor([0.0, 1.0]),
    }
    model = _SpyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    timing = temporal_timing_from_bundle(bundle)

    if step == "supervised":
        mafnet_supervised_train_step(
            model,
            batch,
            optimizer,
            temporal_timing=timing,
            loss_config=MAFNetLossConfig(random_observed_mask_rate=1.0),
        )
    else:
        mafnet_pretrain_step(
            model,
            batch,
            optimizer,
            temporal_timing=timing,
            mask_rate=1.0,
        )

    mask_seen, delta_seen, count_seen = model.received[0]
    assert torch.count_nonzero(mask_seen) == 0
    assert torch.count_nonzero(count_seen) == 0
    assert torch.allclose(delta_seen, torch.ones_like(delta_seen), atol=1e-6)
    assert not torch.allclose(batch["delta_temporal"], delta_seen)
    assert torch.count_nonzero(batch["count_temporal"]) > 0
