"""Fuse six-hour chart trajectories with quantile-encoded bedside summaries."""

from copy import deepcopy

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from models.tabular.bedside_resnet import encode_measurements, fit_knots
from training.callbacks import EarlyStopping


class TrajectoryFusion(nn.Module):
    def __init__(self, static_width, channels):
        super().__init__()
        self.static = nn.Sequential(nn.Dropout(.10), nn.Linear(static_width, 96), nn.LayerNorm(96), nn.SiLU())
        self.recurrent = nn.GRU(channels * 3, 64, batch_first=True)
        self.output = nn.Sequential(nn.LayerNorm(224), nn.Linear(224, 96), nn.SiLU(),
                                    nn.Dropout(.30), nn.Linear(96, 1))

    def forward(self, static, series):
        seq, _ = self.recurrent(series)
        return self.output(torch.cat([self.static(static), seq[:, -1], seq.amax(dim=1)], dim=1)).squeeze(-1)


def sequence_scale(series):
    observed = series.reshape(-1, series.shape[-1])
    centers = np.zeros(series.shape[-1], dtype="float32")
    scales = np.ones_like(centers)
    for j, col in enumerate(observed.T):
        values = col[np.isfinite(col)]
        if len(values):
            low, mid, high = np.quantile(values, [.1, .5, .9])
            centers[j], scales[j] = mid, max(high - low, 1.e-4)
    return centers, scales


def encode_series(series, center, scale):
    mask = np.isfinite(series)
    values = np.where(mask, np.clip((series - center) / scale, -5, 5), 0)
    steps = np.arange(series.shape[1])[None, :, None]
    last = np.maximum.accumulate(np.where(mask, steps, -series.shape[1]), axis=1)
    since = np.minimum(steps - last, series.shape[1]) / series.shape[1]
    return np.concatenate([values, mask, since], axis=2).astype("float32")


class TrajectoryEnsemble:
    def __init__(self, knots, center, scale, models):
        self.knots, self.center, self.scale, self.models = knots, center, scale, models

    @classmethod
    def fit(cls, x, series, y, xv, sv, yv, *, device, seeds=(1, 2, 3)):
        knots = fit_knots(x.to_numpy())
        center, scale = sequence_scale(series)
        static = torch.from_numpy(encode_measurements(x.to_numpy(), knots)).to(device)
        temporal = torch.from_numpy(encode_series(series, center, scale)).to(device)
        valid_x = torch.from_numpy(encode_measurements(xv.to_numpy(), knots)).to(device)
        valid_s = torch.from_numpy(encode_series(sv, center, scale)).to(device)
        labels = torch.as_tensor(y.to_numpy(), dtype=torch.float32, device=device)
        models = []
        for seed in seeds:
            torch.manual_seed(seed)
            model = TrajectoryFusion(static.shape[1], len(center)).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.0008, weight_decay=.015)
            stop = EarlyStopping(patience=7)
            for _ in range(45):
                model.train()
                for idx in torch.randperm(len(y), device=device).split(256):
                    optimizer.zero_grad(set_to_none=True)
                    loss = nn.functional.binary_cross_entropy_with_logits(model(static[idx], temporal[idx]), labels[idx])
                    loss.backward()
                    optimizer.step()
                model.eval()
                with torch.no_grad():
                    ap = average_precision_score(yv, model(valid_x, valid_s).cpu().numpy())
                if stop.best_score is None or ap > stop.best_score:
                    best = deepcopy(model.state_dict())
                if stop.step(ap):
                    break
            model.load_state_dict(best)
            models.append(model.cpu().eval())
        return cls(knots, center, scale, models)

    @torch.inference_mode()
    def predict(self, x, series):
        static = torch.from_numpy(encode_measurements(x.to_numpy(), self.knots))
        temporal = torch.from_numpy(encode_series(series, self.center, self.scale))
        return np.mean([model(static, temporal).sigmoid().numpy() for model in self.models], axis=0)
