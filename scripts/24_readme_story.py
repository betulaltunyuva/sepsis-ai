"""README "story in four charts" cards: simple charts with large text, readable at small size.

Summaries of the detailed figures of step 16. Each card carries a single message:
  story_1_shortcut.png     sepsis rate among the patients still recorded (the shortcut)
  story_2_impact.png       utility by horizon: in the first 48 hours the score halves
  story_3_negative.png     shortcut-free training does not fix hospital B
  story_4_adaptation.png   fine-tuning with local data does

Output: reports/figures/readme/story_*.png (English), reports/figures/readme/tr/story_*.png (Turkish)
Run:  python scripts/24_readme_story.py   (after steps 17, 19 and 21)
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sepsisai.config import DATASET_PARQUET, FIGURES_DIR, LABEL, REPORTS_DIR

RESULTS_DIR = REPORTS_DIR / "results"
OUT_DIRS = {"en": FIGURES_DIR / "readme", "tr": FIGURES_DIR / "readme" / "tr"}

SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, VIOLET, PINK = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e87ba4"

TEXT = {
    "en": {
        "s1_title": "Long stays almost always mean sepsis",
        "s1_y": "Septic among patients\nstill recorded", "s1_x": "Hour in ICU",
        "s1_note": "hour 72: {v}", "s1_all": "all patients: {v}",
        "s2_title": "Scored on the first 48 h, the score halves",
        "s2_x": "Evaluated part of each record", "s2_y": "Normalized utility",
        "s2_h": ["24 h", "36 h", "48 h", "60 h", "full"],
        "s2_lines": {"internal": "LightGBM, internal", "external": "LightGBM, hospital B", "sirs": "SIRS, internal"},
        "s2_band": "shortcut cannot act here",
        "s3_title": "No shortcut, still no transfer to B",
        "s3_x": "Utility on hospital B, first 48 h\n(mean ± std of 3 seeds)",
        "s3_variants": {"lgbm": "Current model", "lgbm_no_time": "No time features",
                        "lgbm_h48": "Trained on first 48 h", "lgbm_h48_no_time": "First 48 h, no time"},
        "s4_title": "Local data fixes it",
        "s4_x": "Hospital-B patients used", "s4_y": "Utility on B, first 48 h",
        "s4_lines": {"finetune": "Fine-tuning", "threshold": "Threshold only", "no_adapt": "No adaptation"},
        "num": lambda v, d=3: f"{v:.{d}f}", "pct": lambda v: f"{v:.0f}%", "int": lambda n: f"{n:,}",
    },
    "tr": {
        "s1_title": "Uzun yatış neredeyse sepsis demek",
        "s1_y": "Kayıtta kalanlar\narasında sepsis", "s1_x": "Yoğun bakımdaki saat",
        "s1_note": "72. saat: {v}", "s1_all": "tüm hastalar: {v}",
        "s2_title": "İlk 48 saatte skor yarıya iniyor",
        "s2_x": "Kaydın değerlendirilen kısmı", "s2_y": "Normalize utility",
        "s2_h": ["24 sa", "36 sa", "48 sa", "60 sa", "tamamı"],
        "s2_lines": {"internal": "LightGBM, iç test", "external": "LightGBM, B hastanesi", "sirs": "SIRS, iç test"},
        "s2_band": "burada kısayol çalışamaz",
        "s3_title": "Kısayolsuz eğitim de B'ye taşınmıyor",
        "s3_x": "B hastanesinde utility, ilk 48 sa\n(3 tohumun ortalaması ± std)",
        "s3_variants": {"lgbm": "Mevcut model", "lgbm_no_time": "Zaman bilgisi yok",
                        "lgbm_h48": "İlk 48 sa ile eğitim", "lgbm_h48_no_time": "İlk 48 sa, zamansız"},
        "s4_title": "Yerel veri sorunu çözüyor",
        "s4_x": "B hastanesinden kullanılan hasta", "s4_y": "B'de utility, ilk 48 sa",
        "s4_lines": {"finetune": "İnce ayar", "threshold": "Sadece eşik", "no_adapt": "Uyarlama yok"},
        "num": lambda v, d=3: f"{v:.{d}f}".replace(".", ","), "pct": lambda v: f"%{v:.0f}",
        "int": lambda n: f"{n:,}".replace(",", "."),
    },
}

plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold"})


def card(title: str):
    fig, ax = plt.subplots(figsize=(5.4, 3.7), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, length=0, labelsize=11)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.suptitle(title, x=0.02, ha="left", fontsize=14, fontweight="bold", color=INK)
    return fig, ax


def save(fig, lang: str, name: str) -> None:
    OUT_DIRS[lang].mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT_DIRS[lang] / name, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def stay_share():
    d = pd.read_parquet(DATASET_PARQUET, columns=["patient_id", LABEL])
    g = d.groupby("patient_id")
    p = pd.DataFrame({"n": g.size(), "sepsis": g[LABEL].max().astype(bool)})
    hours = np.arange(0, 121)
    share = np.array([100 * p.loc[p["n"] > h, "sepsis"].mean() for h in hours])
    return hours, share, 100 * p["sepsis"].mean()


def story_shortcut(lang, hours, share, overall) -> None:
    t = TEXT[lang]
    fig, ax = card(t["s1_title"])
    ax.fill_between(hours, 0, share, color=BLUE, alpha=0.12, lw=0)
    ax.plot(hours, share, color=BLUE, lw=2.8)
    ax.axhline(overall, color=MUTED, ls="--", lw=1.2)
    ax.text(118, overall + 3, t["s1_all"].format(v=t["pct"](overall)), ha="right", fontsize=10.5, color=MUTED)
    ax.plot(72, share[72], "o", ms=10, color=BLUE, mec=SURFACE, mew=2)
    ax.annotate(t["s1_note"].format(v=t["pct"](share[72])), (72, share[72]), xytext=(-12, 14),
                textcoords="offset points", ha="right", fontsize=13, fontweight="bold", color=INK)
    ax.set(xlim=(0, 120), ylim=(0, 100))
    ax.set_xticks(range(0, 121, 24))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: t["pct"](v)))
    ax.set_xlabel(t["s1_x"], color=INK_2)
    ax.set_ylabel(t["s1_y"], color=INK_2, fontsize=11)
    save(fig, lang, "story_1_shortcut.png")


def story_impact(lang) -> None:
    t = TEXT[lang]
    hz = pd.DataFrame(json.loads((RESULTS_DIR / "09_truncation.json").read_text(encoding="utf-8"))["horizons"])
    hz = hz.set_index(["setup", "model", "horizon"])["utility"]
    keys = ["first 24 h", "first 36 h", "first 48 h", "first 60 h", "full record"]
    get = lambda setup, model: [hz.loc[(setup, model, h)] for h in keys]  # noqa: E731
    lines = {"internal": (get("internal", "lgbm"), BLUE, "-"), "external": (get("external", "lgbm"), ORANGE, "-"),
             "sirs": (get("internal", "sirs"), MUTED, "--")}
    fig, ax = card(t["s2_title"])
    xs = np.arange(len(keys))
    ax.axvspan(-0.35, 2.25, color=GRID, alpha=0.45, lw=0)
    ax.text(0.95, 0.535, t["s2_band"], ha="center", va="top", fontsize=10.5, color=INK_2, style="italic")
    for key, (y, color, ls) in lines.items():
        ax.plot(xs, y, ls, marker="o", color=color, lw=2.6, ms=7, mec=SURFACE, mew=1.5, label=t["s2_lines"][key])
    y_int = lines["internal"][0]
    for i in (2, 4):
        ax.annotate(t["num"](y_int[i]), (i, y_int[i]), xytext=(0, 10), textcoords="offset points", ha="center",
                    fontsize=12.5, fontweight="bold", color=BLUE)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xticks(xs, t["s2_h"])
    ax.set_xlim(-0.35, 4.35)
    ax.set_ylim(-0.05, 0.55)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: t["num"](v, 1)))
    ax.set_xlabel(t["s2_x"], color=INK_2)
    ax.set_ylabel(t["s2_y"], color=INK_2, fontsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.8), frameon=False, fontsize=9.5)
    save(fig, lang, "story_2_impact.png")


def story_negative(lang) -> None:
    t = TEXT[lang]
    r = json.loads((RESULTS_DIR / "10_shortcut_free.json").read_text(encoding="utf-8"))
    rows = pd.DataFrame(r["rows"]).query("horizon == 'first 48 h' and test == 'external'")
    sirs = pd.DataFrame(r["intervals_h48"]).query("variant == 'sirs' and test == 'external'")["utility"].iloc[0]
    variants = list(t["s3_variants"])
    stats = rows.groupby("variant")["utility"].agg(["mean", "std"]).reindex(variants)
    colors = [BLUE, ORANGE, AQUA, VIOLET]
    fig, ax = card(t["s3_title"])
    ax.grid(axis="y", visible=False)
    y = np.arange(len(variants))[::-1]
    ax.barh(y, stats["mean"], xerr=stats["std"], color=colors, height=0.62,
            error_kw=dict(ecolor=INK_2, lw=1.2, capsize=4))
    for yi, m, s in zip(y, stats["mean"], stats["std"]):
        ax.text(max(m + s, sirs) + 0.004, yi, t["num"](m), va="center", fontsize=11.5, color=INK)
    ax.axvline(sirs, color=PINK, lw=2, ls="--")
    ax.text(sirs, len(variants) - 0.45, f"SIRS {t['num'](sirs)}", ha="center", va="bottom", fontsize=11,
            color="#b8467a", fontweight="bold")
    ax.set_yticks(y, [t["s3_variants"][v] for v in variants], fontsize=11, color=INK)
    ax.set_ylim(-0.6, len(variants) - 0.1)
    ax.set_xlim(0, 0.085)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: t["num"](v, 2)))
    ax.set_xlabel(t["s3_x"], color=INK_2, fontsize=10.5)
    save(fig, lang, "story_3_negative.png")


def story_adaptation(lang) -> None:
    t = TEXT[lang]
    r = json.loads((RESULTS_DIR / "11_adaptation.json").read_text(encoding="utf-8"))
    rows, sizes = pd.DataFrame(r["rows"]), r["sample_sizes"]
    agg = rows.groupby(["strategy", "n"])["utility"].agg(["mean", "std"])
    fig, ax = card(t["s4_title"])
    for s, color, ls in [("finetune", BLUE, "-"), ("threshold", ORANGE, "-"), ("no_adapt", MUTED, "--")]:
        d = agg.loc[s].reindex(sizes)
        mean, std = d["mean"], d["std"].fillna(0)
        ax.plot(sizes, mean, ls, marker="o", color=color, lw=2.6, ms=6, mec=SURFACE, mew=1.3, label=t["s4_lines"][s])
        if s != "no_adapt":
            ax.fill_between(sizes, mean - std, mean + std, color=color, alpha=0.13, lw=0)
    ft = agg.loc["finetune"]
    for n in (5000, 10000):
        ax.annotate(t["num"](ft.loc[n, "mean"]), (n, ft.loc[n, "mean"]), xytext=(-6, 10),
                    textcoords="offset points", ha="right" if n == 10000 else "center",
                    fontsize=12.5, fontweight="bold", color=BLUE)
    ax.set_xscale("log")
    shown = [250, 1000, 5000, 10000]
    ax.set_xticks(shown, [t["int"](n) for n in shown])
    ax.minorticks_off()
    ax.set_ylim(-0.05, 0.22)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: t["num"](v, 2)))
    ax.set_xlabel(t["s4_x"], color=INK_2)
    ax.set_ylabel(t["s4_y"], color=INK_2, fontsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    save(fig, lang, "story_4_adaptation.png")


if __name__ == "__main__":
    curve = stay_share()
    for lang in ["en", "tr"]:
        story_shortcut(lang, *curve)
        story_impact(lang)
        story_negative(lang)
        story_adaptation(lang)
    print(f"Kaydedildi: {OUT_DIRS['en']} ve {OUT_DIRS['tr']} (her birinde 4 kart)")
