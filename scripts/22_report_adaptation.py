"""Builds the "hospital adaptation" report and figure from the outputs of 21_hospital_adaptation.py.

Output: reports/11_hospital_adaptation.md, reports/figures/adaptation.png
Run:  python scripts/22_report_adaptation.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sepsisai.config import FIGURES_DIR, REPORTS_DIR

RESULTS_DIR = REPORTS_DIR / "results"
NAMES = {"no_adapt": "No adaptation (A threshold)", "threshold": "Threshold only (chosen on B)",
         "finetune": "Fine-tuning (A model + B data)", "b_only": "B-only model", "sirs": "SIRS (threshold chosen on B)"}
STRATEGIES = list(NAMES)
COLORS = {"no_adapt": "#898781", "threshold": "#eb6834", "finetune": "#2a78d6", "b_only": "#1baf7a",
          "sirs": "#e87ba4"}
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def f(v, d=3) -> str:
    return f"{v:.{d}f}".replace("-", "−")


def n_label(n: int) -> str:
    return f"{n:,}"


def verdict(c) -> str:
    if c["lower_95"] > 0:
        return "significantly better"
    if c["upper_95"] < 0:
        return "significantly worse"
    return "not distinguishable"


def ci_text(c) -> str:
    return f"{'+' if c['diff'] > 0 else ''}{f(c['diff'])} [{f(c['lower_95'])}, {f(c['upper_95'])}]"


def figure(agg: pd.DataFrame, sizes: list[int]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), facecolor=SURFACE)
    for ax, metric, ylabel in [(axes[0], "utility", "Normalized utility (B test, first 48 h)"),
                               (axes[1], "auroc", "AUROC (B test, first 48 h)")]:
        ax.set_facecolor(SURFACE)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=MUTED, length=0, labelsize=9)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in STRATEGIES:
            d = agg[(agg["strategy"] == s)].set_index("n").reindex(sizes)
            mean, std = d[(metric, "mean")], d[(metric, "std")].fillna(0)
            ls = "--" if s in ("no_adapt", "sirs") else "-"
            ax.plot(sizes, mean, ls, marker="o", ms=5, color=COLORS[s], lw=2, mec=SURFACE, mew=1.2, label=NAMES[s])
            ax.fill_between(sizes, mean - std, mean + std, color=COLORS[s], alpha=0.12, lw=0)
        ax.set_xscale("log")
        ax.set_xticks(sizes, [n_label(n) for n in sizes])
        ax.minorticks_off()
        ax.set_xlabel("Patients used from hospital B (log scale)", fontsize=9.5, color=INK_2)
        ax.set_ylabel(ylabel, fontsize=9.5, color=INK_2)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f(v, 2)))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.04), ncol=5, frameon=False, fontsize=8.5)
    fig.suptitle("Hospital adaptation: how much data from B is needed? (line: mean of 5 repeats, band: ±1 std)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.5, 0.005, "On AUROC \"no adaptation\" and \"threshold only\" are the same (the model does not change)",
             fontsize=8, color=MUTED, ha="center")
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(FIGURES_DIR / "adaptation.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    r = json.loads((RESULTS_DIR / "11_adaptation.json").read_text(encoding="utf-8"))
    rows = pd.DataFrame(r["rows"])
    iv = pd.DataFrame(r["intervals"])
    cmp_ = pd.DataFrame(r["comparisons"])
    sizes = r["sample_sizes"]
    agg = rows.groupby(["strategy", "n"])[["utility", "auroc"]].agg(["mean", "std"]).reset_index()
    figure(agg, sizes)

    def mean_std_table(metric: str) -> str:
        out = {}
        for n in sizes:
            col = []
            for s in STRATEGIES:
                d = agg[(agg["strategy"] == s) & (agg["n"] == n)].iloc[0]
                col.append(f"{f(d[(metric, 'mean')])} ± {f(d[(metric, 'std')])}")
            out[n_label(n)] = col
        return pd.DataFrame(out, index=[NAMES[s] for s in STRATEGIES]).to_markdown()

    septic = rows[rows["strategy"] == "no_adapt"].groupby("n")["septic_in_sample"].agg(["mean", "min", "max"])
    septic_tbl = pd.DataFrame({
        "patients used from B": [n_label(n) for n in sizes],
        "septic patients in the sample (mean, min–max)": [
            f"{septic.loc[n, 'mean']:.0f} ({septic.loc[n, 'min']}–{septic.loc[n, 'max']})" for n in sizes],
    }).to_markdown(index=False, disable_numparse=True)  # keep "1,000" as text

    def ci_table(n: int) -> str:
        t = iv[iv["n"] == n].set_index("strategy").reindex(STRATEGIES)
        return pd.DataFrame({"utility [95% CI]": [f"{f(a)} [{f(b)}, {f(c)}]" for a, b, c in
                                                  zip(t["utility"], t["lower_95"], t["upper_95"])]},
                            index=[NAMES[s] for s in STRATEGIES]).to_markdown()

    def cmp_table(n: int) -> str:
        c = cmp_[cmp_["n"] == n]
        return pd.DataFrame([{"comparison": f"{NAMES[x['a']]} − {NAMES[x['b']]}", "difference [95% CI]": ci_text(x),
                              "result": verdict(x)} for x in c.to_dict("records")]).to_markdown(index=False)

    lines = [
        "# 11. Hospital Adaptation",
        "",
        "## Question",
        "",
        "Stage 10 showed that removing the shortcut does not fix the transfer to another hospital: models trained on "
        "A stayed at the level of the clinical rule (SIRS) in the first 48 hours of hospital B. The question of this "
        "stage: **if a small amount of data is collected from B, how much does the model improve, and how many "
        "patients are enough?**",
        "",
        "## Method",
        "",
        f"- B's 20,000 patients were split in two, keeping the sepsis rate: an **adaptation pool** (10,000) and the "
        f"**B test set** ({n_label(r['test_patients'])} patients, {r['test_septic_patients']} of them septic in the "
        "first 48 hours). No adaptation step touched the test set (`splits/hospital_b_adaptation.csv`).",
        f"- Samples of {', '.join(n_label(n) for n in sizes)} patients were drawn from the pool; each size was "
        f"repeated {r['repeats']} times with different patients.",
        "- Starting model: stage 10's \"trained on first 48 h\" LightGBM (trained on A).",
        f"- All training, threshold selection and evaluation used the first {r['horizon']} hours of each patient.",
        "",
        "| Strategy | What is done |",
        "|---|---|",
        "| No adaptation | The A model with the threshold chosen on A's validation set (today's situation) |",
        "| Threshold only | The same A model; the threshold is re-chosen on the whole B sample. The model does not "
        "change |",
        "| Fine-tuning | 100 new trees are added to the A model using 70% of the B sample (learning rate 0.02); the "
        "threshold is chosen on the other 30% |",
        "| B-only model | A is forgotten; a model is trained from scratch on 70% of the B sample; threshold on the "
        "other 30% |",
        "| SIRS | The clinical rule; threshold chosen on the whole B sample |",
        "",
        "Number of septic patients in the samples (note how few there are in the small samples):",
        "",
        septic_tbl,
        "",
        "## Results",
        "",
        "![](figures/adaptation.png)",
        "",
        "### Utility (mean ± std over 5 repeats)",
        "",
        mean_std_table("utility"),
        "",
        "### AUROC (mean ± std over 5 repeats)",
        "",
        mean_std_table("auroc"),
        "",
    ]
    for n in sorted(iv["n"].unique()):
        lines += [f"### With {n_label(int(n))} patients: confidence intervals and comparisons (first repeat)", "",
                  ci_table(n), "", cmp_table(n), ""]
    u = lambda s, n, k="mean": agg[(agg["strategy"] == s) & (agg["n"] == n)].iloc[0][("utility", k)]  # noqa: E731
    a = lambda s, n: agg[(agg["strategy"] == s) & (agg["n"] == n)].iloc[0][("auroc", "mean")]  # noqa: E731
    c = lambda n, x, y: cmp_.query("n == @n and a == @x and b == @y").iloc[0]  # noqa: E731
    small, big = sizes[0], sizes[-1]
    reliable = next(n for n in sizes if u("finetune", n, "std") < 0.025 and u("finetune", n) > 2 * u("no_adapt", n))
    septic_reliable = int(round(septic.loc[reliable, "mean"]))
    ft_big, ft_vs_b_big = c(big, "finetune", "no_adapt"), c(big, "b_only", "finetune")
    th_vals = [u("threshold", n) for n in sizes]
    lines += [
        "## Findings",
        "",
        f"1. **Changing only the threshold does not help.** However much data there is, the threshold chosen on B "
        f"stays between {f(min(th_vals))} and {f(max(th_vals))}; without adaptation {f(u('no_adapt', small))}. "
        f"The problem is not the threshold but how the model ranks patients: the A model's AUROC on B is "
        f"{f(a('no_adapt', small))}.",
        f"2. **With enough data fine-tuning is strong and reliable.** From {n_label(reliable)} patients on it is "
        f"consistent across repeats: {f(u('finetune', reliable))} ± {f(u('finetune', reliable, 'std'))}. With "
        f"{n_label(big)} patients {f(u('finetune', big))} ± {f(u('finetune', big, 'std'))}; in the first repeat the "
        f"difference from no adaptation is {ci_text(ft_big)} ({verdict(ft_big)}). This is above the score the same "
        "model gets in its own hospital (A → A, 0.149).",
        f"3. **With small samples the result depends on luck.** At {n_label(small)}–{n_label(sizes[3])} patients "
        f"the standard deviation of fine-tuning is {f(min(u('finetune', n, 'std') for n in sizes[:4]))}–"
        f"{f(max(u('finetune', n, 'std') for n in sizes[:4]))}; in some repeats it falls below even the unadapted "
        "model. With very few septic patients in the sample (see the table) the threshold cannot be chosen reliably.",
        f"4. **The model improves even with little data; choosing the threshold is the hard part.** Fine-tuning "
        f"raises AUROC from {f(a('no_adapt', small))} to {f(a('finetune', small))} even with {n_label(small)} "
        f"patients, and it rises steadily with more data to {f(a('finetune', big))} at {n_label(big)} patients. The "
        "large swings in utility most likely come from the threshold being chosen with few septic patients (it is "
        "chosen on 30% of the sample).",
        f"5. **A's knowledge helps.** Fine-tuning beats the B model trained from scratch at every size; at "
        f"{n_label(big)} patients {f(u('finetune', big))} vs. {f(u('b_only', big))} (B only − fine-tuning = "
        f"{ci_text(ft_vs_b_big)}, {verdict(ft_vs_b_big)}). With small samples the model trained from scratch is "
        "worse than even the unadapted A model.",
        f"6. **Adapting the clinical rule changes nothing.** Even with its threshold chosen on B, SIRS scores "
        f"{f(u('sirs', small))}–{f(u('sirs', big))}.",
        "",
        "## What does it mean?",
        "",
        "In a new hospital this model **cannot be used as it is**: it stays at the level of the clinical rule, and "
        "tuning only the alarm threshold does not fix that. But when **the A model is fine-tuned with data from the "
        f"new hospital**, performance rises clearly, and with {n_label(big)} patients it passes the level it reaches "
        f"in its own hospital. The practical takeaway: a reliable adaptation needs about **{n_label(reliable)} ICU "
        f"patients** from the new hospital (~{septic_reliable} septic patients in this dataset); with fewer, the "
        "result depends on luck.",
        "",
        "**Limitations and next steps:**",
        "",
        "- The fine-tuning settings (100 trees, learning rate 0.02) were kept fixed; more cautious settings for small "
        "samples, or choosing the threshold with more patients (e.g. cross-validation), could reduce the swings with "
        "small samples.",
        "- Only one new hospital (B) was tested; whether the finding holds in other hospitals is unknown.",
        "- In real use adaptation data accumulates over time; a continuously updated model should be studied "
        "separately.",
        "",
    ]

    out = REPORTS_DIR / "11_hospital_adaptation.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(mean_std_table("utility"))
    print()
    print(mean_std_table("auroc"))
    for n in sorted(iv["n"].unique()):
        print(f"\n== N={n}")
        print(cmp_table(n))


if __name__ == "__main__":
    main()
