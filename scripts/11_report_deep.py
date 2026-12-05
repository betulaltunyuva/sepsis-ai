"""Builds the stage-5 report from the outputs of 10_train_deep.py.

Output: reports/05_deep_learning.md
Run:  python scripts/11_report_deep.py
"""

import json

import pandas as pd

from sepsisai.config import REPORTS_DIR

RESULTS_DIR = REPORTS_DIR / "results"
NAMES = {
    "lgbm": "LightGBM (stage 4, 194 hand-crafted features)",
    "gru": "GRU (raw sequence)",
    "transformer": "Causal Transformer (raw sequence)",
    "lgbm+gru": "LightGBM + GRU average",
}
SETUPS = {"internal": "Internal test", "same_hospital": "A → A", "external": "A → B (external validation)"}


def main() -> None:
    res = pd.DataFrame(json.loads((RESULTS_DIR / "05_metrics.json").read_text(encoding="utf-8")))
    r = res.set_index(["setup", "model"])
    u = lambda s, m: r.loc[(s, m), "utility"]  # noqa: E731

    summary = res.pivot(index="model", columns="setup", values="utility").loc[list(NAMES), list(SETUPS)]
    summary.index = [NAMES[m] for m in summary.index]
    summary.columns = [SETUPS[s] for s in summary.columns]

    def detail(setup: str) -> str:
        t = res[res["setup"] == setup].set_index("model").loc[
            list(NAMES), ["utility", "auroc", "auprc", "alarm_rate_%", "threshold"]]
        t = t.rename(columns={"alarm_rate_%": "alarm_rate_%"})
        t.index = [NAMES[m] for m in t.index]
        return t.round(3).to_markdown()

    drop = {m: u("same_hospital", m) - u("external", m) for m in NAMES}
    drops = pd.Series(drop).rename(index=NAMES).rename("A→A minus A→B").round(3)
    ens_gain_int = u("internal", "lgbm+gru") - u("internal", "lgbm")
    ens_gain_ext = u("external", "lgbm+gru") - u("external", "lgbm")

    lines = [
        "# 5. Deep Learning: GRU and Causal Transformer",
        "",
        "## Approach",
        "",
        "LightGBM was given 194 hand-crafted features (trends, clinical scores...). The sequence models were given "
        "only **raw** information for each hour and were expected to learn the trends themselves:",
        "",
        "- last measured value (34), whether it was measured in this hour (34), time since the last measurement "
        "(34), age/gender/unit/time (7)",
        "- **GRU:** steps through the hours, summarizing the patient's history in a memory vector",
        "- **Causal Transformer:** each hour attends to itself and all earlier hours; future hours are masked",
        "- **LightGBM + GRU:** the average of the two models' logits (combining models that make different kinds "
        "of errors)",
        "",
        "Neither model can see the future; `tests/test_deep.py` checks this. Training: hourly weighted cross-"
        "entropy, AdamW, early stopping on validation AUPRC. The threshold was chosen on the validation set by "
        "utility.",
        "",
        "## Summary (test sets, normalized utility)",
        "",
        summary.round(3).to_markdown(),
        "",
        "## Detail: internal test",
        "",
        detail("internal"),
        "",
        "## Detail: A → B external validation",
        "",
        detail("external"),
        "",
        "## How much is lost when the hospital changes?",
        "",
        "The same A model, on A's test patients and on hospital B:",
        "",
        drops.to_frame().to_markdown(),
        "",
        "## Interpretation",
        "",
        f"1. **In the same hospitals LightGBM leads clearly.** Internal test: LightGBM {u('internal', 'lgbm'):.3f}, "
        f"GRU {u('internal', 'gru'):.3f}, Transformer {u('internal', 'transformer'):.3f}. This is a common result "
        "on tabular data: at this data size, hand-crafted features (trends, clinical scores, measurement rates) are "
        "stronger than what a deep model learns on its own.",
        f"2. **But the Transformer transfers best to the other hospital.** On hospital B: Transformer "
        f"{u('external', 'transformer'):.3f}, LightGBM {u('external', 'lgbm'):.3f}, GRU {u('external', 'gru'):.3f}. "
        f"When the hospital changes the Transformer loses {drop['transformer']:.2f} points; LightGBM "
        f"{drop['lgbm']:.2f}, GRU {drop['gru']:.2f}. A possible explanation: LightGBM's features and tree splits "
        "fit hospital A's measurement habits (such as how often tests are ordered) more tightly.",
        f"3. **The gap between GRU and Transformer is striking.** With the same inputs the GRU drops much more on B "
        f"than the Transformer ({drop['gru']:.2f} vs. {drop['transformer']:.2f}). The Transformer can look at the "
        "whole history directly at every hour; the GRU squeezes the history into a single memory vector, and this "
        "compression may be more prone to memorizing A-specific patterns.",
        f"4. **Combining did not help.** The LightGBM + GRU average changes the score by {ens_gain_int:+.3f} on the "
        f"internal test and {ens_gain_ext:+.3f} on B. AUPRC rises slightly, but alarm timing gets worse.",
        "5. **Limitation:** each model was trained once with a single random seed and without confidence intervals. "
        "Differences of 0.01-0.02 may be noise; the Transformer's lead on B (0.272 vs. 0.262) is a hopeful sign, "
        "not a firm result. Stage 8 (08_results.md) repeats the training with three seeds and adds patient-level "
        "bootstrap confidence intervals: with those, the lead on B disappears.",
        "",
    ]
    out = REPORTS_DIR / "05_deep_learning.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
