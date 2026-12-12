"""Record-length shortcut check for hourly clinical prediction datasets.

In PhysioNet/CinC 2019 the records of septic patients end a few hours after sepsis onset, while non-septic
patients stay until discharge. Being still recorded after many hours then reveals the outcome, and a model can score
well by learning only how long the patient has been there (see reports/09_shortcut_impact.md). This module checks
any dataset of hourly records (one row per patient per time step, with a 0/1 label per row) for the same shortcut,
before a model is trained on it.

It measures four things:

  enrichment    at every time step t: the share of positive patients among those still recorded at step t (who
                stayed more than t steps), divided by the share among all patients. A large value means that staying in the data reveals
                the outcome.
  time AUROC    how well the time step alone separates positive from negative rows: every row is scored with the
                label rate of its time step (time steps with fewer than `min_patients` patients are pooled).
                0.5 means time says nothing. (In-sample, so an upper bound for a model that sees only time.)
  tail          for positive patients: how many steps are recorded after the first positive label. A short tail
                means records stop soon after the event.
  stay length   median number of steps of positive and negative patients.

Each measure is turned into a flag when it passes a threshold (constants below), and the flags into a verdict:
two or more flags "likely", one "possible", none "not detected". The suggested evaluation horizon H is the first time
step t at which the positive share among patients still recorded at step t exceeds SAFE_ENRICHMENT times the
overall share: evaluating only each patient's first H steps keeps the shortcut small.

Use:
  from sepsisai.shortcut_check import check
  result = check(df, id_col="patient_id", time_col="hour", label_col="SepsisLabel")
  print(result.to_markdown())

Command line (CSV or Parquet; writes shortcut_check.md, .json and .png to --out):
  python -m sepsisai.shortcut_check data.parquet --id patient_id --time hour --label SepsisLabel --out reports/
"""

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

MIN_PATIENTS = 100        # time steps with fewer patients still recorded are pooled
TIME_AUROC_FLAG = 0.65    # time alone separates the labels this well
ENRICHMENT_FLAG = 3.0     # positives are this many times more common among those still recorded
TAIL_FLAG = 12            # 90% of positive records stop within this many steps of the first positive label
SAFE_ENRICHMENT = 2.0     # suggested horizon: positives at most this many times more common than overall


@dataclass
class ShortcutCheck:
    name: str
    patients: int
    positives: int
    positive_rate: float                  # % of patients with any positive label
    stay_positive: float                  # median steps recorded
    stay_negative: float
    tail_median: float                    # steps recorded after the first positive label
    tail_p90: float
    time_auroc: float
    max_enrichment: float
    max_enrichment_step: int
    suggested_horizon: int | None         # None: the share never exceeds SAFE_ENRICHMENT × overall
    flags: list[str] = field(default_factory=list)
    curve: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)

    @property
    def verdict(self) -> str:
        return ["not detected", "possible", "likely"][min(len(self.flags), 2)]

    def summary(self) -> dict:
        d = asdict(self) | {"verdict": self.verdict}
        d.pop("curve")
        return d

    def to_markdown(self) -> str:
        rows = [
            ("Patients (positive)", f"{self.patients:,} ({self.positives:,}, {self.positive_rate:.1f}%)"),
            ("Median steps recorded: positive / negative", f"{self.stay_positive:.0f} / {self.stay_negative:.0f}"),
            ("Steps recorded after the first positive label: median / 90th percentile",
             f"{self.tail_median:.0f} / {self.tail_p90:.0f}"),
            ("Time-only AUROC (row labels)", f"{self.time_auroc:.3f}"),
            ("Largest enrichment among those still recorded",
             f"{self.max_enrichment:.1f}× at step {self.max_enrichment_step}"),
            ("Suggested evaluation horizon",
             "none needed" if self.suggested_horizon is None else f"first {self.suggested_horizon} steps"),
        ]
        lines = [f"### Record-length shortcut check: {self.name}", "",
                 f"**Verdict: {self.verdict}** ({len(self.flags)} of 3 flags)", "",
                 "| Measure | Value |", "|---|---|"] + [f"| {a} | {b} |" for a, b in rows]
        if self.flags:
            lines += ["", "Flags:"] + [f"- {f}" for f in self.flags]
        return "\n".join(lines) + "\n"


def check(df: pd.DataFrame, id_col: str, label_col: str, time_col: str | None = None, name: str = "dataset",
          min_patients: int = MIN_PATIENTS) -> ShortcutCheck:
    """Checks hourly records for the record-length shortcut.

    df: one row per patient per time step; label_col is 0/1 per row (a patient is positive if any row is 1).
    time_col: used only to order each patient's rows; time is counted in steps from each patient's first row.
    """
    d = df[[id_col, label_col] + ([time_col] if time_col else [])]
    if time_col:
        d = d.sort_values([id_col, time_col], kind="stable")
    ids = d[id_col].to_numpy()
    y = d[label_col].to_numpy().astype(np.int8)
    step = d.groupby(id_col, sort=False).cumcount().to_numpy()

    g = pd.DataFrame({"id": ids, "y": y, "step": step}).groupby("id", sort=False)
    stays = pd.DataFrame({"steps": g.size(), "positive": g["y"].max().astype(bool)})
    first_pos = g["y"].agg(lambda s: int(np.argmax(s.to_numpy())) if s.any() else -1)
    pos = stays["positive"]
    tail = (stays.loc[pos, "steps"] - first_pos[pos] - 1).to_numpy()
    rate = pos.mean()

    # share of positive patients among those still recorded after t steps
    lengths = stays["steps"].to_numpy()
    max_t = int(np.sort(lengths)[-min_patients]) - 1 if len(lengths) >= min_patients else 0
    n_at = np.bincount(lengths, minlength=max_t + 2)
    still = n_at[::-1].cumsum()[::-1]                                 # patients with more than t steps: still[t+1]
    n_pos_at = np.bincount(lengths[pos.to_numpy()], minlength=len(n_at))
    still_pos = n_pos_at[::-1].cumsum()[::-1]
    t = np.arange(0, max_t + 1)
    curve = pd.DataFrame({"step": t, "patients": still[t + 1], "positive_%": 100 * still_pos[t + 1] / still[t + 1]})
    curve["enrichment"] = curve["positive_%"] / (100 * rate) if rate > 0 else np.nan

    above = curve.index[curve["enrichment"] > SAFE_ENRICHMENT]
    horizon = int(curve.loc[above[0], "step"]) if len(above) else None
    i_max = int(curve["enrichment"].idxmax()) if rate > 0 else 0

    # time-only AUROC: score every row with its time step's label rate (late steps pooled)
    pooled = np.minimum(step, max_t)
    step_rate = pd.Series(y).groupby(pooled).mean()
    time_auroc = float(roc_auc_score(y, step_rate.loc[pooled].to_numpy())) if 0 < y.sum() < len(y) else 0.5

    result = ShortcutCheck(
        name=name, patients=len(stays), positives=int(pos.sum()), positive_rate=round(100 * float(rate), 2),
        stay_positive=float(stays.loc[pos, "steps"].median()) if pos.any() else float("nan"),
        stay_negative=float(stays.loc[~pos, "steps"].median()) if (~pos).any() else float("nan"),
        tail_median=float(np.median(tail)) if len(tail) else float("nan"),
        tail_p90=float(np.percentile(tail, 90)) if len(tail) else float("nan"),
        time_auroc=round(time_auroc, 4), max_enrichment=round(float(curve.loc[i_max, "enrichment"]), 2),
        max_enrichment_step=int(curve.loc[i_max, "step"]), suggested_horizon=horizon, curve=curve,
    )
    if result.time_auroc >= TIME_AUROC_FLAG:
        result.flags.append(f"Time alone separates positive from negative rows (AUROC {result.time_auroc:.2f} "
                            f"≥ {TIME_AUROC_FLAG}).")
    if result.max_enrichment >= ENRICHMENT_FLAG:
        result.flags.append(f"Among patients still recorded at step {result.max_enrichment_step}, positives are "
                            f"{result.max_enrichment:.1f}× as common as overall (≥ {ENRICHMENT_FLAG:g}×).")
    if result.tail_p90 <= TAIL_FLAG:
        result.flags.append(f"90% of positive records stop within {result.tail_p90:.0f} steps of the first positive "
                            f"label (≤ {TAIL_FLAG}).")
    return result


def figure(result: ShortcutCheck, path: Path, ax=None) -> None:
    """Share of positives among patients still recorded, against time step (with patients remaining)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surface, ink, muted, grid, red, blue = "#fcfcfb", "#0b0b0b", "#898781", "#e1e0d9", "#c0392b", "#aed6f1"
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7.5, 3.8), facecolor=surface)
    ax.set_facecolor(surface)
    c = result.curve
    ax2 = ax.twinx()
    ax2.fill_between(c["step"], c["patients"], color=blue, alpha=0.6, lw=0)
    ax2.set_ylim(0, c["patients"].max() * 1.05)
    ax2.set_ylabel("patients still recorded", color=muted, fontsize=8.5)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.plot(c["step"], c["positive_%"], color=red, lw=2.4)
    ax.axhline(result.positive_rate, color=muted, ls="--", lw=1)
    ax.annotate(f"all patients {result.positive_rate:.1f}%", (c["step"].max(), result.positive_rate),
                xytext=(-2, 4), textcoords="offset points", ha="right", fontsize=8, color=muted)
    if result.suggested_horizon is not None:
        ax.axvline(result.suggested_horizon, color=ink, lw=1, ls=":")
        right = result.suggested_horizon > 0.7 * c["step"].max()   # keep the label inside the plot
        ax.annotate(f"suggested horizon: {result.suggested_horizon}", (result.suggested_horizon, 97),
                    xytext=(-4 if right else 4, 0), textcoords="offset points", fontsize=8, color=ink, va="top",
                    ha="right" if right else "left")
    ax.set_ylim(0, 100)
    ax.set_xlim(0, c["step"].max())
    ax.set_ylabel("positive among those still recorded (%)", color=red, fontsize=8.5)
    ax.set_xlabel("time step (from each patient's first record)", fontsize=8.5, color=muted)
    ax.set_title(f"{result.name}\nverdict: {result.verdict} · time-only AUROC {result.time_auroc:.2f}",
                 fontsize=10, color=ink, loc="left")
    for a in (ax, ax2):
        for s in ["top"]:
            a.spines[s].set_visible(False)
        a.tick_params(colors=muted, labelsize=8, length=0)
    ax.grid(axis="y", color=grid, lw=0.8)
    if own:
        fig.tight_layout()
        fig.savefig(path, dpi=150, facecolor=surface)
        plt.close(fig)


def main(argv: list[str] | None = None) -> ShortcutCheck:
    p = argparse.ArgumentParser(description="Check hourly clinical records for the record-length shortcut.")
    p.add_argument("data", type=Path, help="CSV or Parquet file, one row per patient per time step")
    p.add_argument("--id", required=True, help="patient id column")
    p.add_argument("--label", required=True, help="0/1 label column (per row)")
    p.add_argument("--time", help="time column used to order each patient's rows (default: file order)")
    p.add_argument("--out", type=Path, help="folder for shortcut_check.md, .json and .png")
    a = p.parse_args(argv)
    cols = [a.id, a.label] + ([a.time] if a.time else [])
    df = pd.read_parquet(a.data, columns=cols) if a.data.suffix == ".parquet" else pd.read_csv(a.data, usecols=cols)
    result = check(df, id_col=a.id, label_col=a.label, time_col=a.time, name=a.data.name)
    print(result.to_markdown())
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "shortcut_check.md").write_text(result.to_markdown(), encoding="utf-8")
        (a.out / "shortcut_check.json").write_text(json.dumps(result.summary(), indent=1), encoding="utf-8")
        figure(result, a.out / "shortcut_check.png")
    return result


if __name__ == "__main__":
    main()
