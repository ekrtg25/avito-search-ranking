"""Fit the context models that make up the first-level ensemble."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from assemble_anchor import standardize


PLR_FEATURES = (
    "pctr", "pctr_rank", "lctr_frommax", "lp", "la", "lp_med_dev", "stem_cover", "q_cover",
    "char3_q", "char2_q", "num_cover", "user_item_views_7d", "user_logcat_views_7d",
    "price_vs_user_logcat_median_7d", "user_views_7d",
)


class FourierFeatures(nn.Module):
    def __init__(self, features, width):
        super().__init__()
        self.norm = nn.LayerNorm(features)
        self.frequency = nn.Parameter(.3 * torch.randn(features, 8))
        self.projection = nn.Parameter(torch.randn(features, 17, 8) / math.sqrt(17))
        self.bias = nn.Parameter(torch.zeros(features, 8))
        self.output = nn.Linear(features * 8, width)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, values):
        source = self.norm(values).unsqueeze(-1)
        phase = 2 * math.pi * source * self.frequency
        periodic = torch.cat((source, phase.sin(), phase.cos()), dim=-1)
        projected = torch.einsum("bsfc,fcd->bsfd", periodic, self.projection)
        return self.output(F.silu(projected + self.bias).flatten(-2))


class SearchRanker(nn.Module):
    def __init__(self, features, periodic=()):
        super().__init__()
        width = 48
        self.input = nn.Sequential(nn.Linear(features, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(.07))
        self.candidate = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2),
                                       nn.GELU(), nn.Linear(width * 2, width))
        self.periodic = FourierFeatures(len(periodic), width) if periodic else None
        self.register_buffer("periodic_index", torch.tensor(periodic, dtype=torch.long), persistent=False)
        self.pool_query = nn.Parameter(torch.zeros(1, 1, width))
        self.pool = nn.MultiheadAttention(width, 4, dropout=.08, batch_first=True)
        self.attention = nn.MultiheadAttention(width, 4, dropout=.08, batch_first=True)
        self.attn_norm = nn.LayerNorm(width)
        self.feed_norm = nn.LayerNorm(width)
        self.feed = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(), nn.Dropout(.08),
                                  nn.Linear(width * 4, width))
        self.drop = nn.Dropout(.08)
        self.head = nn.Sequential(nn.LayerNorm(width * 3), nn.Linear(width * 3, width),
                                  nn.GELU(), nn.Dropout(.07), nn.Linear(width, 1))

    def forward(self, features, mask):
        candidates = self.input(features)
        if self.periodic is not None:
            candidates = candidates + self.periodic(features.index_select(-1, self.periodic_index))
        candidates = candidates + self.candidate(candidates)
        x = self.attn_norm(candidates)
        attended = self.attention(x, x, x, key_padding_mask=mask, need_weights=False)[0]
        candidates = candidates + self.drop(attended)
        candidates = candidates + self.drop(self.feed(self.feed_norm(candidates)))
        query = self.pool_query.expand(len(candidates), -1, -1)
        context = self.pool(query, candidates, candidates, key_padding_mask=mask, need_weights=False)[0]
        values = torch.cat((candidates, candidates - context, candidates * context), dim=-1)
        return self.head(values).squeeze(-1)


class Searches:
    def __init__(self, features, sizes, target=None, teacher=None, batch=128):
        self.features = features
        self.sizes = sizes.astype(np.int64)
        self.offset = np.r_[0, self.sizes.cumsum()[:-1]]
        self.group = np.repeat(np.arange(len(sizes)), self.sizes)
        self.target = target
        self.teacher = teacher
        self.batch = batch
        bands = np.digitize(sizes, [8, 16, 24, 32, 36, 48, 64, 80])
        self.buckets = [np.flatnonzero(bands == k) for k in np.unique(bands)]
        if target is not None:
            ideal = np.lexsort((-target.astype(np.float64), self.group))
            position = np.arange(len(target)) - self.offset[self.group]
            top = position < 10
            gains = target[ideal[top]] / np.log2(position[top] + 2)
            self.ideal = np.bincount(self.group[top], gains, minlength=len(sizes)).clip(min=1)

    def batches(self, rng=None, labels=False):
        batches = []
        for bucket in self.buckets:
            order = bucket if rng is None else rng.permutation(bucket)
            batches.extend(order[i:i + self.batch] for i in range(0, len(order), self.batch))
        if rng is not None:
            rng.shuffle(batches)
        for ids in batches:
            count = self.sizes[ids, None]
            step = np.arange(count.max())
            mask = step >= count
            rows = self.offset[ids, None] + np.minimum(step, count - 1)
            features = torch.from_numpy(self.features[rows])
            padding = torch.from_numpy(mask)
            if not labels:
                yield features, padding, rows[~mask]
                continue
            gain = self.target[rows].astype(np.float32)
            gain[mask] = 0
            target = (gain / self.ideal[ids, None]).astype(np.float32)
            if self.teacher is not None:
                hint = self.teacher[rows] / 1.15
                hint[mask] = -np.inf
                soft = np.exp(hint - hint.max(axis=1, keepdims=True))
                soft *= target.sum(axis=1, keepdims=True) / soft.sum(axis=1, keepdims=True)
                target = (.65 * target + .35 * soft).astype(np.float32)
            yield features, padding, torch.from_numpy(target)


def transform(train, test):
    train = np.sign(train) * np.log1p(np.abs(train))
    test = np.sign(test) * np.log1p(np.abs(test))
    empty = np.isnan(train).all(axis=0)
    train[:, empty] = 0
    test[:, empty] = 0
    center = np.nanmean(train, axis=0)
    scale = np.nanstd(train, axis=0).clip(.03)
    missing_columns = np.isnan(train).any(axis=0)

    def format_values(values):
        missing = ~np.isfinite(values[:, missing_columns])
        normalized = np.nan_to_num((values - center) / scale).clip(-8, 8)
        return np.ascontiguousarray(np.column_stack((normalized, missing)), dtype=np.float32)

    return format_values(train), format_values(test)


def epoch(model, data, optimizer, rng, device, soft=None, hidden_columns=()):
    model.train()
    for features, mask, target in data.batches(rng, labels=soft is None):
        features, mask = features.to(device), mask.to(device)
        if soft is None:
            target = target.to(device)
        else:
            features[..., hidden_columns] = 0
            values = torch.zeros(mask.shape, device=device)
            values[~mask] = torch.from_numpy(soft[target]).to(device)
            target = F.softmax(values.masked_fill(mask, -1e4), dim=1)
        output = model(features, mask).masked_fill(mask, -1e4)
        loss = -(target * output.log_softmax(dim=1)).sum(dim=1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if soft is None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()


@torch.no_grad()
def predict(model, data, device):
    model.eval()
    scores = np.empty(len(data.features), dtype=np.float32)
    for features, mask, rows in data.batches():
        scores[rows] = model(features.to(device), mask.to(device))[~mask.to(device)].cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite context scores")
    return scores


def fit(train, test, periodic, device, seed, epochs, snapshot_epochs, pretraining=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SearchRanker(train.features.shape[1], periodic=periodic).to(device)
    if pretraining is None:
        rate, decay, minimum = .0015, .02, .00035
    else:
        data, targets, columns, steps = pretraining
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0013, weight_decay=.025)
        for step in range(steps):
            epoch(model, data, optimizer, rng, device, soft=targets, hidden_columns=columns)
            print(f"pCTR pretraining epoch {step + 1}",flush=True)
        rate, decay, minimum = .0011, .026, .00025
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=minimum)
    snapshots = []
    for step in range(1, max(snapshot_epochs) + 1):
        epoch(model, train, optimizer, rng, device)
        scheduler.step()
        print(f"listwise epoch {step}",flush=True)
        if step in snapshot_epochs:
            scores = predict(model, test, device)
            snapshots.append(scores if len(snapshot_epochs) == 1 else standardize(test.group, scores))
    return np.mean(snapshots, axis=0).astype(np.float32)
