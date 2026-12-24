"""Which "significant" differences survive a correction for multiple comparisons?

Collects every utility and AUROC difference that the reports call significant or not (saved results only, no
retraining), and applies Holm's correction twice: within each report's family of tests, and over all unique tests
at once. "Best minus worst" subgroup gaps pick their two groups after seeing the data, so their p-values are first
multiplied by the number of group pairs.

Output: reports/20_multiple_comparisons.md, reports/results/20_multiple_comparisons.json
Run:  python scripts/40_multiple_comparisons.py   (after steps 14, 17, 19, 21, 26, 28, 30, 33 and 39; seconds)
"""

import json
import re

import pandas as pd

from sepsisai.config import REPORTS_DIR
from sepsisai.stats import holm, interval_p

RESULTS_DIR = REPORTS_DIR / "results"
ALPHA = 0.05
MODELS = {
    "lgbm": "LightGBM", "lgbm_no_time": "LightGBM without time", "transformer": "Transformer", "gru": "GRU",
    "sirs": "SIRS", "lgbm_h48": "trained on 48 h", "lgbm_h48_no_time": "trained on 48 h without time",
    "no_adapt": "no adaptation", "threshold": "threshold only", "finetune": "fine-tuning", "b_only": "B-only model",
    "lgbm_no_unit": "without unit fields", "global": "one threshold", "unit": "per-unit max utility",
    "equal": "equal false alarms", "global_A": "one threshold (A)", "global_B": "one threshold (B)",
    "unit_A": "per-unit max utility (A)", "unit_B": "per-unit max utility (B)", "equal_A": "equal false alarms (A)",
    "equal_B": "equal false alarms (B)", "winner": "challenge winner", "fixed": "main model",
    "fixed_rerun": "main settings retrained", "tuned": "tuned",
}
TESTS = {"internal": "internal", "same_hospital": "A → A", "external": "A → B"}
UNITS = {"micu": "medical ICU", "sicu": "surgical ICU", "unknown": "unit not recorded"}
ATTRS = {"age_group": "age", "sex": "sex", "gender": "sex", "unit": "ICU unit", "icu_unit": "ICU unit",
         "hospital": "hospital"}


def load(name: str) -> dict:
    return json.loads((RESULTS_DIR / f"{name}.json").read_text(encoding="utf-8"))


def collect() -> pd.DataFrame:
    rows = []

    def add(family, test, what, d, pairs=1):
        lo, hi = d.get("lower_95", d.get("lo")), d.get("upper_95", d.get("hi"))
        rows.append({"family": family, "test": test, "comparison": what, "diff": d["diff"], "lo": lo, "hi": hi,
                     "pairs": pairs, "share_below": d.get("P(diff<=0)")})

    def versus(d):
        return f"{MODELS[d['a']]} − {MODELS[d['b']]}"

    r = load("08_robustness")
    for d in r["comparisons"]:
        add("Models, complete records (report 8)", TESTS[d["test"]], versus(d), d)
    for d in r["hospital_drop_compare"]:
        add("Models, complete records (report 8)", "A → A minus A → B", "loss of " + versus(d), d)
    for d in load("09_truncation")["comparisons_h48"]:
        add("Models, first 48 h (report 9)", TESTS[d["setup"]], versus(d), d)
    for d in load("10_shortcut_free")["comparisons_h48"]:
        add("Training without the shortcut (report 10)", TESTS[d["test"]], versus(d), d)
    for d in load("11_adaptation")["comparisons"]:
        add("Hospital adaptation (report 11)", f"B, {d['n']:,} patients", versus(d), d)

    r = load("12_calibration_subgroups")
    sub = pd.DataFrame(r["subgroups"])
    for d in r["subgroup_gaps"]:
        k = int(((sub["test"] == d["test"]) & (sub["attribute"] == d["attribute"])).sum())
        attr = ATTRS.get(d["attribute"], d["attribute"])
        metric = "utility" if d["metric"] == "utility" else "AUROC, first 48 h"
        best, worst = UNITS.get(d["best"], d["best"]), UNITS.get(d["worst"], d["worst"])
        add("Subgroups (report 12)", TESTS.get(d["test"], d["test"]), f"{attr}, {metric}: {best} − {worst}", d,
            k * (k - 1) // 2)

    r = load("13_no_unit")
    for d in r["comparisons"]:
        add("ICU-unit fields (report 13)", TESTS[d["test"]], versus(d), d)
    for d in r["unit_intervals"]:
        if "diff" in d:
            add("ICU-unit fields (report 13)", TESTS[d["test"]],
                f"{UNITS[d['unit']]}: without unit fields − LightGBM", d)
    for d in r["unit_gaps"]:
        add("ICU-unit fields (report 13)", TESTS[d["test"]],
            f"{MODELS[d['variant']]}: {UNITS[d['best']]} − {UNITS[d['worst']]}", d, 3)

    r = load("14_unit_thresholds")
    for d in r["comparisons"]:
        add("Per-unit thresholds (report 14)", TESTS[d["setup"]], versus(d), d)
    for d in r["unit_gaps"]:
        add("Per-unit thresholds (report 14)", TESTS[d["setup"]],
            f"{MODELS[d['strategy']]}: {UNITS[d['best']]} − {UNITS[d['worst']]}", d, 3)

    for d in load("15_challenge_winner")["comparisons"]:
        add("Challenge winner (report 15)", f"{TESTS[d['test']]}, {d['horizon']}", versus(d), d)
    for setup, res in load("19_tuning")["setups"].items():
        for window, name in [("complete", "full record"), ("first_48h", "first 48 h")]:
            for key, d in res[window].items():
                if "_minus_" in key:
                    a, b = key.split("_minus_")
                    add("Tuning (report 19)", f"{TESTS[setup]}, {name}", f"{MODELS[a]} − {MODELS[b]}", d)
    df = pd.DataFrame(rows)

    # The same test can be saved twice in one report (a − b and b − a) and again in another report
    lo, hi = df["lo"].where(df["diff"] >= 0, -df["hi"]), df["hi"].where(df["diff"] >= 0, -df["lo"])
    df["key"] = [f"{abs(d):.3f}|{a + 0:.3f}|{b + 0:.3f}" for d, a, b in zip(df["diff"], lo, hi)]
    return df.drop_duplicates(["family", "key"]).reset_index(drop=True)


def correct(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["before"] = (df["lo"] > 0) | (df["hi"] < 0)              # what the reports called significant
    df["p"] = (interval_p(df["diff"], df["lo"], df["hi"]) * df["pairs"]).clip(upper=1)
    df["p_family"] = df.groupby("family", sort=False)["p"].transform(lambda p: holm(p))
    unique = df.sort_values("pairs", ascending=False).drop_duplicates("key")
    df["p_all"] = df["key"].map(dict(zip(unique["key"], holm(unique["p"]))))
    df["family_ok"] = df["before"] & (df["p_family"] < ALPHA)
    df["all_ok"] = df["before"] & (df["p_all"] < ALPHA)
    # Check on the normal approximation: the same family correction with p-values counted from the draws
    q = df["share_below"].astype(float)
    counted = (2 * (pd.concat([q, 1 - q], axis=1).min(axis=1) * 1000 + 1) / 1001).clip(upper=1)
    df["p_counted"] = counted.where(q.notna(), df["p"])
    df["counted_ok"] = df["before"] & (df.groupby("family", sort=False)["p_counted"].transform(lambda p: holm(p)) < ALPHA)
    return df


def main() -> None:
    df = correct(collect())
    df.drop(columns=["key"]).to_json(RESULTS_DIR / "20_multiple_comparisons.json", orient="records", indent=1,
                                     force_ascii=False)
    report(df)


def p_text(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def table(rows: pd.DataFrame, family: bool) -> str:
    out = []
    for r in rows.itertuples():
        row = {"Report": r.family.split("(report ")[1].rstrip(")")} if family else {}
        row |= {"Test set": r.test, "Comparison": r.comparison,
                "Difference [95% CI]": f"{r.diff:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]", "p": p_text(r.p),
                "Holm, within report": p_text(r.p_family), "Holm, all tests": p_text(r.p_all),
                "Verdict": "not significant before" if not r.before else "holds in both" if r.all_ok and r.family_ok
                else "holds within its report" if r.family_ok else "no longer significant"}
        out.append(row)
    return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)


def report(df: pd.DataFrame) -> None:
    def get(report_no: int, test: str, comparison: str):
        x = df[df["family"].str.endswith(f"(report {report_no})") & (df["test"] == test) & (df["comparison"] == comparison)]
        assert len(x) == 1, (report_no, test, comparison, len(x))
        return x.iloc[0]

    def cite(r) -> str:
        return (f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}], adjusted p {p_text(r['p_family'])} within its report, "
                f"{p_text(r['p_all'])} over all tests")

    def expect(r, family_ok: bool, all_ok: bool) -> str:  # the sentence around it must still be true
        assert (r["family_ok"], r["all_ok"]) == (family_ok, all_ok), (r["comparison"], r["family_ok"], r["all_ok"])
        return cite(r)

    n, before = df["key"].nunique(), df[df["before"]]["key"].nunique()
    fam, everything = df[df["family_ok"]]["key"].nunique(), df[df["all_ok"]]["key"].nunique()
    counted = df[df["family_ok"] & ~df["counted_ok"]]
    s = df.groupby("family", sort=False).agg(Tests=("p", "size"), before=("before", "sum"), fam=("family_ok", "sum"),
                                             every=("all_ok", "sum")).reset_index()
    s.columns = ["Family", "Tests", "Significant in the report", "After Holm within the report", "After Holm over all tests"]

    lines = [
        "# 20. Correction for Multiple Comparisons",
        "",
        "## Question",
        "",
        "The reports call a difference significant when its 95% interval excludes zero, one comparison at a time. With "
        "many comparisons some will pass by chance. Which findings survive a correction?",
        "",
        "## Method",
        "",
        f"- **Tests:** every paired or between-group difference with a saved interval in reports 8–15 and 19: {len(df)} "
        f"entries, {n} of them different (some comparisons appear in more than one report).",
        "- **p-values:** two-sided, from the estimate and the width of its bootstrap interval (normal approximation). "
        "Counting bootstrap draws below zero cannot give a p-value under about 0.002 with 1,000 draws, too coarse for "
        "this many tests.",
        "- **Best-minus-worst gaps:** reports 12–14 compare the best and the worst subgroup, chosen after seeing the "
        "scores. Their p-values are first multiplied by the number of possible group pairs (3 for ICU units, 6 for age).",
        "- **Correction:** Holm's method, which keeps the chance of any false positive at or below 5% and stays valid when "
        "tests share patients. It is applied within each report and, as the strictest reading, over all different "
        "tests at once.",
        "- **Defined afterwards:** the families (one per report) were set after the results were known. The all-tests "
        "column does not depend on that choice.",
        "",
        "## Results",
        "",
        f"Of {before} different comparisons called significant, **{fam} hold within their report and {everything} hold over "
        "all tests**.",
        "",
        s.to_markdown(index=False),
        "",
        "### Significant before, but not after at least one correction",
        "",
        table(df[df["before"] & ~(df["family_ok"] & df["all_ok"])], True),
        "",
        "## Findings",
        "",
        "1. **The main conclusions hold under the strictest correction.** LightGBM beats SIRS on the internal first 48 "
        f"hours ({expect(get(9, 'internal', 'LightGBM − SIRS'), True, True)}). Fine-tuning with 10,000 local patients beats no "
        f"adaptation ({expect(get(11, 'B, 10,000 patients', 'fine-tuning − no adaptation'), True, True)}). The challenge winner "
        "keeps more signal than LightGBM on hospital B's first 48 hours "
        f"({expect(get(15, 'A → B, first 48 h', 'challenge winner − LightGBM'), True, True)}). On hospital B, medical-ICU patients "
        "score lower than patients with no recorded unit "
        f"({expect(get(12, 'A → B', 'ICU unit, utility: unit not recorded − medical ICU'), True, True)}).",
        "2. **The utility gain from equal-false-alarm thresholds is no longer significant** "
        f"({expect(get(14, 'A → B', 'equal false alarms (B) − one threshold (B)'), False, False)}). The rule still balances "
        "false alarms across units; the supported claim is that it does so without a measurable loss of utility, not "
        "that it raises utility.",
        "3. **The age difference in AUROC on hospital B is no longer significant** "
        f"({expect(get(12, 'A → B', 'age, AUROC, first 48 h: 80+ − <45'), False, False)}). Report 12 already called it weak.",
        "4. **The small gains from tuning are no longer significant** (tuned − main settings retrained, internal first 48 h: "
        f"{expect(get(19, 'internal, first 48 h', 'tuned − main settings retrained'), False, False)}). The larger shift from "
        "retraining alone holds "
        f"({expect(get(19, 'internal, first 48 h', 'main settings retrained − main model'), True, True)}).",
        "5. **The advantage of fine-tuning over a B-only model at 10,000 patients depends on the correction** (B-only − "
        f"fine-tuning: {expect(get(11, 'B, 10,000 patients', 'B-only model − fine-tuning'), True, False)}).",
        "6. **A correction does not replace several seeds.** The advantage of the model without time features on hospital B "
        f"survives even the strictest correction ({expect(get(10, 'A → B', 'LightGBM without time − LightGBM'), True, True)}), "
        "and so does the medical-ICU gain without the unit fields "
        f"({expect(get(13, 'A → B', 'medical ICU: without unit fields − LightGBM'), True, True)}); neither was consistent over three "
        "training seeds (reports 10 and 13). The intervals measure which patients were drawn, not how training "
        "happened to go, so a small p-value from a single seed is not enough.",
        "",
        "## Limits",
        "",
        "- \"No longer significant\" does not mean \"no difference\"; Holm's method is conservative, more so for tests that "
        "share patients.",
        f"- With p-values counted from the draws instead, {len(counted)} of the entries that hold within their report would "
        "not: " + "; ".join(f"{r.comparison} ({r.test}, report {r.family.split('(report ')[1].rstrip(')')})"
                            for r in counted.itertuples()) + ". Part of this is the 0.002 floor; these entries are the "
        "least certain of those that hold.",
        "- Not covered: reports 21 and 22, written later and corrected within themselves; the decision curves (report 18), whose intervals are read threshold by threshold, and estimates that "
        "are not comparisons (calibration, the shortcut check).",
        "",
        "## All comparisons",
        "",
    ]
    for name, g in df.groupby("family", sort=False):
        lines += [f"### {name}", "", table(g, False), ""]
    (REPORTS_DIR / "20_multiple_comparisons.md").write_text(re.sub(r"(?<=[\[( ])-(?=\d)", "−", "\n".join(lines)),
                                                          encoding="utf-8")


if __name__ == "__main__":
    main()
