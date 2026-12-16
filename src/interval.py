"""Interval for the main finding: how much does neighbourhood add to what a listing is?

The main finding (docs/index.md): where a listing is matters less than what it is.
We measure it as out-of-sample R^2 of three models on log price:
  B  neighbourhood alone
  F  listing features, no location
  G  neighbourhood + room type + listing features
and the gain from adding neighbourhood to the listing features, R^2(G) - R^2(F).

The interval is a 95% bootstrap percentile interval (Week 9): resample the listings with
replacement B times and recompute the statistic on each resample.
Predictions are made once (5-fold out-of-fold on June; fit on June, score September),
so each resample only re-scores them. The pipelines are not refit.

Two versions:
  listings  resample listings (the Week 9 bootstrap)
  hosts     resample hosts, keeping each host's listings together, because listings of one host
            are not independent

Outputs: metrics/interval.json, docs/interval.md
Run: python src/interval.py
"""
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold, cross_val_predict

try:
    from src.model import JUNE, MODELS, N_FOLDS, SEED, SEPT, build_model
    from src.train import load_clean_listings
except ImportError:
    from model import JUNE, MODELS, N_FOLDS, SEED, SEPT, build_model
    from train import load_clean_listings

METRICS_PATH = Path("metrics/interval.json")
REPORT_PATH = Path("docs/interval.md")

B_LISTINGS = 2000
B_HOSTS = 2000
BOOT_SEED = 5110
KEEP = {
    "B": "B. Neighbourhood alone",
    "F": "F. Listing features, no location",
    "G": "G. Neighbourhood + room type + listing features",
}


def r2_listings(y, preds, rng, B=B_LISTINGS):
    """R^2 on B resamples of the listings. preds is a dict of predictions, one per model.

    All models are scored on the same resamples, so differences between them are paired.
    """
    idx = rng.integers(0, len(y), size=(B, len(y)))  # B resamples, each of size n
    yb = y[idx]
    sst = ((yb - yb.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    return {name: 1 - ((y - pred)[idx] ** 2).sum(axis=1) / sst for name, pred in preds.items()}


def r2_hosts(y, preds, host_codes, rng, B=B_HOSTS):
    """R^2 on B resamples of the hosts. preds is a dict of predictions, one per model.

    Each resample draws hosts with replacement. A listing counts as many times as its
    host was drawn, so a host's listings stay together.
    """
    _, host_codes = np.unique(host_codes, return_inverse=True)
    n_hosts = int(host_codes.max()) + 1
    out = {name: np.empty(B) for name in preds}
    for b in range(B):
        w = np.bincount(rng.integers(0, n_hosts, size=n_hosts), minlength=n_hosts)[host_codes]
        ybar = (w * y).sum() / w.sum()
        sst = (w * (y - ybar) ** 2).sum()
        for name, pred in preds.items():
            out[name][b] = 1 - (w * (y - pred) ** 2).sum() / sst
    return out


def r2_point(y, pred):
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def summarise(point, boot):
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "estimate": round(float(point), 4),
        "se": round(float(boot.std()), 4),
        "lo": round(float(lo), 4),
        "hi": round(float(hi), 4),
    }


def predictions(june, sept):
    """Out-of-fold June predictions and June-to-September predictions for B, F and G."""
    cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    y_june = june["log_price"].to_numpy()
    out_june, out_sept = {}, {}
    for key, name in KEEP.items():
        num, cat, poly = MODELS[name][0], MODELS[name][1], MODELS[name][2]
        cols = num + cat
        out_june[key] = cross_val_predict(build_model(num, cat, poly), june[cols], y_june, cv=cv)
        out_sept[key] = build_model(num, cat, poly).fit(june[cols], y_june).predict(sept[cols])
    return out_june, out_sept


def interval_block(y, preds, host_ids):
    """Point estimates and 95% intervals for R^2 of B, F, G and the gain G - F."""
    rng = np.random.default_rng(BOOT_SEED)
    boot_l = r2_listings(y, preds, rng)
    boot_h = r2_hosts(y, preds, host_ids, rng)

    block = {}
    for label, boot in (("listings", boot_l), ("hosts", boot_h)):
        rows = {k: summarise(r2_point(y, preds[k]), boot[k]) for k in preds}
        gain_point = r2_point(y, preds["G"]) - r2_point(y, preds["F"])
        rows["gain_G_minus_F"] = summarise(gain_point, boot["G"] - boot["F"])
        block[label] = rows
    return block


def run_interval() -> dict:
    df = load_clean_listings()
    assert not df["host_id"].isna().any(), "Missing host_id values found"
    june = df[df["snapshot"] == JUNE].reset_index(drop=True)
    sept = df[df["snapshot"] == SEPT].reset_index(drop=True)
    pred_june, pred_sept = predictions(june, sept)

    june_codes = june["host_id"].astype("category").cat.codes.to_numpy()
    sept_codes = sept["host_id"].astype("category").cat.codes.to_numpy()
    payload = {
        "method": "95% bootstrap percentile interval",
        "b_listings": B_LISTINGS,
        "b_hosts": B_HOSTS,
        "seed": BOOT_SEED,
        "n_june": int(len(june)),
        "n_sept": int(len(sept)),
        "n_hosts_june": int(june_codes.max() + 1),
        "n_hosts_sept": int(sept_codes.max() + 1),
        "june_cv": interval_block(june["log_price"].to_numpy(), pred_june, june_codes),
        "sept_holdout": interval_block(sept["log_price"].to_numpy(), pred_sept, sept_codes),
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_report(payload)
    print(json.dumps({k: payload[k] for k in ("june_cv", "sept_holdout")}, indent=2))
    return payload


def fmt(r):
    return f"{r['estimate']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"


def write_report(p: dict) -> None:
    rows = []
    for title, key in (("June, 5-fold out-of-fold", "june_cv"), ("September, fit on June", "sept_holdout")):
        for label, name in (("listings", "Resample listings"), ("hosts", "Resample hosts")):
            b = p[key][label]
            rows.append(
                f"| {title} | {name} | {fmt(b['B'])} | {fmt(b['F'])} | {fmt(b['G'])} | **{fmt(b['gain_G_minus_F'])}** |"
            )
    j = p["june_cv"]
    s = p["sept_holdout"]
    text = f"""# Interval for the main finding

Generated by `src/interval.py` (run by `make interval`). Do not edit by hand.

**Main finding:** neighbourhood adds little once we know what the listing is. Neighbourhood alone
explains {j['hosts']['B']['estimate']:.0%} of the variation in log nightly price. Adding it to the listing
features raises R² by **{j['hosts']['gain_G_minus_F']['estimate'] * 100:.1f} percentage points**
(95% interval {j['hosts']['gain_G_minus_F']['lo'] * 100:.1f} to {j['hosts']['gain_G_minus_F']['hi'] * 100:.1f},
resampling hosts).

## Method

- Statistic: out-of-sample R² on log price for model B (neighbourhood alone), model F (listing features, no
  location) and model G (all of them), and the gain G minus F. The models are the ones in `docs/model_results.md`.
- Predictions are made once. For June they are the 5-fold out-of-fold predictions (same folds and seed as
  `src/model.py`). For September they come from fitting on all of June. The R² here is pooled over all
  listings, so it differs a little from the mean of the five fold R² values in `docs/model_results.md`.
- Interval: 95% bootstrap percentile interval. We resample the listings with replacement
  {p['b_listings']:,} times (seed {p['seed']}) and recompute the statistic each time. The models are not refit on
  each resample, so the interval shows the uncertainty from which listings are in the sample, not the
  uncertainty from refitting.
- Second version: resample **hosts** ({p['b_hosts']:,} times), keeping each host's listings together.
  June has {p['n_hosts_june']:,} hosts for {p['n_june']:,} priced listings, and listings of one host are not independent.

## Results (R² with 95% interval)

| Data | Resampling | B. Neighbourhood alone | F. Listing features | G. All | Gain G minus F |
|---|---|---|---|---|---|
{chr(10).join(rows)}

## What this says

- The gain from neighbourhood is small and its interval stays above zero in June: {fmt(j['listings']['gain_G_minus_F'])}
  when we resample listings, {fmt(j['hosts']['gain_G_minus_F'])} when we resample hosts.
- On the September snapshot the gain is {fmt(s['listings']['gain_G_minus_F'])} (listings) and
  {fmt(s['hosts']['gain_G_minus_F'])} (hosts), so the gain is {'similar in size and still above zero' if s['hosts']['gain_G_minus_F']['lo'] > 0 else 'not clearly different from zero'} on the later snapshot.
- The host interval is {'wider' if (j['hosts']['gain_G_minus_F']['hi'] - j['hosts']['gain_G_minus_F']['lo']) > (j['listings']['gain_G_minus_F']['hi'] - j['listings']['gain_G_minus_F']['lo']) else 'not wider'} than the listing interval,
  which is what we expect when one host owns many listings. Quote the host interval as the safer one.

## Population and what we cannot conclude

- **Population:** public Inside Airbnb listings for Boston that have a price above $0 and sit inside the Boston
  bounding box, in the June 15 and September 19, 2026 snapshots. Listings that are hidden, removed or never shown
  are not in the data.
- The interval covers sampling variation among these listings. It does not cover missing prices
  (about 16% of June listings and 20% of September listings have none), the choice of folds, or
  the choice of features.
- The June predictions use shuffled folds that do not keep a host's listings together, and the same hosts appear
  in June and September, so the R² values may be a little high.
- Prices are listed prices, not what guests paid.
- These are associations. The gain from neighbourhood is not the causal effect of a neighbourhood on price.
- The numbers describe these two snapshots. They do not show how Boston prices behave in other months or years.
"""
    REPORT_PATH.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    run_interval()
