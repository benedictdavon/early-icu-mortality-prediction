"""Residual MLP for sparse bedside summaries, with training-only quantile knots."""

from copy import deepcopy

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from training.callbacks import EarlyStopping


def fit_knots(x):
    knots = []
    for column in x.T:
        observed = column[np.isfinite(column)]
        unique = np.unique(observed)
        if len(unique) > 8:
            unique = np.unique(np.quantile(observed, [.01, .10, .25, .50, .75, .90, .99]))
        knots.append(np.unique(unique.astype("float32")))
    return knots


def encode_measurements(x, knots):
    if x.shape[1] != len(knots):
        raise ValueError("Unexpected numerical input width")
    blocks = []
    for column, edges in zip(x.T, knots):
        missing = ~np.isfinite(column)
        blocks.append(missing[:, None])
        if len(edges) >= 2:
            bounded = np.where(missing, edges[0], column)[:, None]
            blocks.append(np.clip((bounded - edges[:-1]) / np.diff(edges), 0, 1))
    return np.concatenate(blocks, axis=1).astype("float32")


class BedsideResNet(nn.Module):
    def __init__(self, input_dim, width=128):
        super().__init__()
        self.input = nn.Sequential(nn.Dropout(0.1), nn.Linear(input_dim, width))
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(),
                          nn.Dropout(0.25), nn.Linear(width, width))
            for _ in range(2)
        ])
        self.output = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, x):
        h = self.input(x)
        for block in self.blocks:
            h = h + block(h)
        return self.output(h).squeeze(-1)


class BedsideNeuralEnsemble:
    def __init__(self, knots, models):
        self.knots = knots
        self.models = models

    @classmethod
    def fit(cls, x, y, xv, yv, *, seeds, device):
        knots = fit_knots(x.to_numpy())
        inputs = torch.from_numpy(encode_measurements(x.to_numpy(), knots)).to(device)
        valid = torch.from_numpy(encode_measurements(xv.to_numpy(), knots)).to(device)
        labels = torch.as_tensor(y.to_numpy(), dtype=torch.float32, device=device)
        models = []
        for seed in seeds:
            torch.manual_seed(seed)
            model = BedsideResNet(inputs.shape[1]).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.0006, weight_decay=0.01)
            stopping = EarlyStopping(patience=8)
            best = None
            for _ in range(60):
                model.train()
                for idx in torch.randperm(len(inputs), device=device).split(256):
                    optimizer.zero_grad(set_to_none=True)
                    loss = nn.functional.binary_cross_entropy_with_logits(model(inputs[idx]), labels[idx])
                    loss.backward()
                    optimizer.step()
                model.eval()
                with torch.no_grad():
                    val_score = average_precision_score(yv, model(valid).cpu().numpy())
                if stopping.best_score is None or val_score > stopping.best_score:
                    best = deepcopy(model.state_dict())
                if stopping.step(val_score):
                    break
            model.load_state_dict(best)
            models.append(model.cpu().eval())
        return cls(knots, models)

    @torch.inference_mode()
    def predict_proba(self, x):
        inputs = torch.from_numpy(encode_measurements(x.to_numpy(), self.knots))
        p = torch.stack([model(inputs).sigmoid() for model in self.models]).mean(0).numpy()
        return np.column_stack([1 - p, p])
