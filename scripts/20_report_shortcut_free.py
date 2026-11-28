"""19_shortcut_free_training.py çıktılarından "kısayolsuz eğitim" raporunu ve grafiğini üretir.

Çıktı: reports/10_kisayolsuz_egitim.md, reports/figures/kisayolsuz_egitim.png
Çalıştırma:  python scripts/20_report_shortcut_free.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sepsisai.config import FIGURES_DIR, REPORTS_DIR
from sepsisai.features import feature_label

RESULTS_DIR = REPORTS_DIR / "results"
NAMES = {"lgbm": "Tam kayıt, tüm özellikler (mevcut)", "lgbm_no_time": "Tam kayıt, zaman bilgisi yok",
         "lgbm_h48": "İlk 48 sa ile eğitim", "lgbm_h48_no_time": "İlk 48 sa ile eğitim, zaman bilgisi yok",
         "sirs": "SIRS (klinik kural)"}
VARIANTS = ["lgbm", "lgbm_no_time", "lgbm_h48", "lgbm_h48_no_time"]
TESTS = {"internal": "İç test", "same_hospital": "A → A", "external": "A → B"}
HORIZONS = ["ilk 24 sa", "ilk 36 sa", "ilk 48 sa", "ilk 60 sa", "tam kayıt"]
COLORS = {"lgbm": "#2a78d6", "lgbm_no_time": "#eb6834", "lgbm_h48": "#1baf7a", "lgbm_h48_no_time": "#6250d6"}
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def f(v, d=3) -> str:
    return f"{v:.{d}f}".replace(".", ",").replace("-", "−")


def verdict(c) -> str:
    if c["alt_%95"] > 0:
        return "anlamlı şekilde daha iyi"
    if c["üst_%95"] < 0:
        return "anlamlı şekilde daha kötü"
    return "ayırt edilemiyor"


def ci_text(c) -> str:
    return f"{'+' if c['fark'] > 0 else ''}{f(c['fark'])} [{f(c['alt_%95'])}, {f(c['üst_%95'])}]"


def figure(rows: pd.DataFrame, sirs: dict) -> None:
    d = rows[rows["horizon"] == "ilk 48 sa"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True, facecolor=SURFACE)
    y = np.arange(len(VARIANTS))[::-1]
    for ax, test in zip(axes, TESTS):
        ax.set_facecolor(SURFACE)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=MUTED, length=0, labelsize=9)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for yi, v in zip(y, VARIANTS):
            u = d[(d["test"] == test) & (d["variant"] == v)]["utility"].to_numpy()
            ax.plot(u, [yi] * len(u), "o", ms=6, color=COLORS[v], alpha=0.45, mec="none")
            ax.plot(u.mean(), yi, "D", ms=9, color=COLORS[v], mec=SURFACE, mew=1.5)
            ax.annotate(f(u.mean()), (u.mean(), yi), xytext=(0, 9), textcoords="offset points", ha="center",
                        fontsize=8.5, color=INK_2)
        ax.axvline(0, color=AXIS, lw=1)
        ax.axvline(sirs[test], color=MUTED, lw=1.2, ls="--")
        ax.annotate("SIRS", (sirs[test], len(VARIANTS) - 0.55), xytext=(3, 0), textcoords="offset points",
                    fontsize=8, color=MUTED, va="center")
        ax.set_title(TESTS[test], fontsize=10.5, color=INK, loc="left")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f(v, 2)))
    axes[0].set_yticks(y, [NAMES[v] for v in VARIANTS], fontsize=9.5, color=INK)
    axes[0].set_ylim(-0.6, len(VARIANTS) - 0.4)
    axes[1].set_xlabel("Normalize utility, her hastanın ilk 48 saati (eşik doğrulama setinin ilk 48 saatinde seçildi)",
                       fontsize=9, color=INK_2, labelpad=8)
    fig.text(0.01, 0.01, "Elmas: 3 tohumun ortalaması · soluk noktalar: tek tek tohumlar · kesikli çizgi: SIRS · "
             "panellerin yatay ölçekleri farklı", fontsize=8, color=MUTED)
    fig.suptitle("Kısayola dayanamayan eğitim: kısayolun işlemediği ilk 48 saatte skorlar", fontsize=11,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES_DIR / "kisayolsuz_egitim.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    r = json.loads((RESULTS_DIR / "10_shortcut_free.json").read_text(encoding="utf-8"))
    rows = pd.DataFrame(r["rows"])
    iv = pd.DataFrame(r["intervals_h48"])
    cmp_ = pd.DataFrame(r["comparisons_h48"])
    shap = pd.DataFrame(r["shap"]).set_index("variant")
    figure(rows, iv[iv["variant"] == "sirs"].set_index("test")["utility"].to_dict())

    agg = rows.groupby(["test", "variant", "horizon"])["utility"].agg(["mean", "std"]).reset_index()
    m = lambda t, v, h="ilk 48 sa": agg.query("test == @t and variant == @v and horizon == @h")["mean"].iloc[0]  # noqa: E731
    c = lambda t, a, b: cmp_.query("test == @t and a == @a and b == @b").iloc[0]  # noqa: E731

    def seed_table(horizon: str) -> str:
        t = agg[agg["horizon"] == horizon].set_index(["variant", "test"])
        out = pd.DataFrame({TESTS[k]: [f"{f(t.loc[(v, k), 'mean'])} ± {f(t.loc[(v, k), 'std'])}" for v in VARIANTS]
                            for k in TESTS}, index=[NAMES[v] for v in VARIANTS])
        return out.to_markdown()

    def horizon_table(test: str) -> str:
        t = agg[agg["test"] == test].pivot(index="variant", columns="horizon", values="mean")
        t = t.reindex(index=VARIANTS, columns=HORIZONS).map(f)
        t.index = [NAMES[v] for v in t.index]
        return t.to_markdown()

    def ci_table() -> str:
        out = {}
        for test in TESTS:
            t = iv[iv["test"] == test].set_index("variant")
            out[TESTS[test]] = [f"{f(t.loc[v, 'utility'])} [{f(t.loc[v, 'alt_%95'])}, {f(t.loc[v, 'üst_%95'])}]"
                                for v in VARIANTS + ["sirs"]]
        return pd.DataFrame(out, index=[NAMES[v] for v in VARIANTS + ["sirs"]]).to_markdown()

    def cmp_table() -> str:
        rows_ = [{"test": TESTS[x["test"]], "karşılaştırma": f"{NAMES[x['a']]} − {NAMES[x['b']]}",
                  "fark [%95 GA]": ci_text(x), "sonuç": verdict(x)} for x in cmp_.to_dict("records")]
        return pd.DataFrame(rows_).to_markdown(index=False)

    shap_tbl = pd.DataFrame({
        "zaman özelliklerinin |SHAP| payı": [f"%{f(shap.loc[v, 'time_share_%'], 1)}" for v in VARIANTS],
        "en önemli 5 özellik": [", ".join(feature_label(x) for x in shap.loc[v, "top5"]) for v in VARIANTS],
    }, index=[NAMES[v] for v in VARIANTS]).to_markdown()

    best_ext = max(VARIANTS, key=lambda v: m("external", v))
    ext48 = rows[(rows["test"] == "external") & (rows["horizon"] == "ilk 48 sa")]
    seeds_of = lambda v: " / ".join(f(x) for x in ext48[ext48["variant"] == v].sort_values("seed")["utility"])  # noqa: E731
    sirs_ext = iv.query("test == 'external' and variant == 'sirs'")["utility"].iloc[0]
    ext_std = agg.query("test == 'external' and horizon == 'ilk 48 sa'")["std"]
    nt_vs_full = c("external", "lgbm_no_time", "lgbm")
    h48_ext = c("external", "lgbm_h48", "lgbm")
    h48nt_int = c("internal", "lgbm_h48_no_time", "lgbm")

    lines = [
        "# 10. Kısayola Dayanamayan Eğitim",
        "",
        "## Soru",
        "",
        "9. aşama, kayıt uzunluğu kısayolunun skorları şişirdiğini ve kısayolun işlemediği ilk 48 saatte "
        "zaman bilgisi olmayan modelin B hastanesine daha iyi taşındığını gösterdi. Bu aşamada şu soruyu "
        "soruyoruz: **Kısayolu öğrenemeyecek şekilde eğitilen bir model, gerçekçi koşullarda ve başka bir "
        "hastanede daha iyi mi?**",
        "",
        "## Yöntem",
        "",
        "Dört LightGBM sürümü, her biri 3 tohumla (42, 7, 123) ve iki düzende (iç test; A'da eğit → A ve B'de test):",
        "",
        "| Sürüm | Özellikler | Eğitim verisi |",
        "|---|---|---|",
        "| Tam kayıt, tüm özellikler (mevcut) | 194 | Tam kayıtlar |",
        "| Tam kayıt, zaman bilgisi yok | 168 (ICULOS ve ölçüm sayıları yok) | Tam kayıtlar |",
        f"| İlk {r['train_horizon']} sa ile eğitim | 194 | Her hastanın sadece ilk {r['train_horizon']} saati |",
        f"| İlk {r['train_horizon']} sa ile eğitim, zaman bilgisi yok | 168 | Her hastanın sadece ilk "
        f"{r['train_horizon']} saati |",
        "",
        "Ufukla eğitilen modeller, kayıtta neredeyse sadece sepsis hastalarının kaldığı ileri saatleri hiç görmez; "
        "erken durdurma da doğrulama setinin ilk 48 saatinde yapılır. Değerlendirme 9. aşamayla aynı: her hastanın "
        "ilk *H* saati, eşik doğrulama setinin aynı ufkunda seçilir. 48 saatte tohum 42 modelleri hasta bazlı "
        "eşleştirilmiş bootstrap (1.000 çekiliş) ile karşılaştırıldı.",
        "",
        "## Sonuçlar",
        "",
        "![](figures/kisayolsuz_egitim.png)",
        "",
        "### İlk 48 saat: 3 tohumun ortalaması ± standart sapma",
        "",
        seed_table("ilk 48 sa"),
        "",
        "### Tam kayıt (standart değerlendirme): 3 tohumun ortalaması ± standart sapma",
        "",
        seed_table("tam kayıt"),
        "",
        "### Ufka göre (3 tohumun ortalaması)",
        "",
        "**A → B**",
        "",
        horizon_table("external"),
        "",
        "**İç test**",
        "",
        horizon_table("internal"),
        "",
        "### İlk 48 saat: güven aralıkları (tohum 42)",
        "",
        ci_table(),
        "",
        cmp_table(),
        "",
        "### Modeller zamana ne kadar yaslanıyor? (SHAP, iç test, ilk 48 saat)",
        "",
        shap_tbl,
        "",
        "## Bulgular",
        "",
        "Bulgular **üç tohumun ortalamasına** dayanıyor. Tablodaki bootstrap güven aralıkları tek bir tohuma (42) "
        "ait; test hastalarının rastgeleliğini ölçer, eğitimin rastgeleliğini ölçmez (bkz. bulgu 6).",
        "",
        f"1. **Kısayolsuz eğitim B hastanesine taşınmayı düzeltmiyor.** B'nin ilk 48 saatinde dört sürümün tohum "
        f"ortalamaları {f(min(m('external', v) for v in VARIANTS))}–{f(max(m('external', v) for v in VARIANTS))}; "
        f"SIRS {f(sirs_ext)}. En yüksek ortalama: {NAMES[best_ext]} ({f(m('external', best_ext))}), ama farklar "
        f"tohumlar arası oynamayla aynı büyüklükte (std {f(ext_std.min())}–{f(ext_std.max())}).",
        f"2. **B'deki tek tohumlu farklar tutarlı değil.** Tohum 42'de İlk 48 sa ile eğitim − mevcut model = "
        f"{ci_text(h48_ext)} ({verdict(h48_ext)}), ama üç tohumun ortalamasında sıralama tersine dönüyor "
        f"({f(m('external', 'lgbm_h48'))} ve {f(m('external', 'lgbm'))}). Bu yüzden B'de sürümler arasında bir "
        "kazanan ilan edilemez.",
        f"3. **Aynı hastanede ufukla eğitmenin bedeli küçük.** İlk 48 saatte tohum ortalamaları: iç testte mevcut "
        f"model {f(m('internal', 'lgbm'))}, İlk 48 sa ile eğitim {f(m('internal', 'lgbm_h48'))} (fark yok denecek "
        f"kadar az); A → A'da {f(m('same_hospital', 'lgbm'))} ve {f(m('same_hospital', 'lgbm_h48'))} (~"
        f"{f(m('same_hospital', 'lgbm') - m('same_hospital', 'lgbm_h48'), 2)} puan düşük; A → A'da eğitim verisi "
        f"yarı yarıya). Zaman bilgisi de çıkarılınca iç testte {f(m('internal', 'lgbm_h48_no_time'))} "
        f"(tohum 42'de fark {ci_text(h48nt_int)}).",
        f"4. **Ufukla eğitilen model zamana daha az yaslanıyor.** SHAP'te zaman özelliklerinin payı "
        f"%{f(shap.loc['lgbm', 'time_share_%'], 1)} → %{f(shap.loc['lgbm_h48', 'time_share_%'], 1)}; "
        "\"Yoğun bakımdaki saat\" en önemli beş özellikten çıkıyor, yerine BUN, kreatinin ve şok indeksi giriyor.",
        f"5. **Standart değerlendirmede bedel:** tam kayıtta mevcut model iç testte {f(m('internal', 'lgbm', 'tam kayıt'))}, "
        f"ufukla eğitilen zaman bilgisiz model {f(m('internal', 'lgbm_h48_no_time', 'tam kayıt'))}. Kısayolu "
        "kullanmayan model, kısayolun ödüllendirildiği standart değerlendirmede doğal olarak daha düşük görünüyor.",
        f"6. **9. aşamadaki bir bulgu tohuma bağlıymış.** 9. aşamada (tek tohum, 42) zaman bilgisiz model B'nin ilk 48 "
        f"saatinde mevcut modelden anlamlı şekilde iyiydi ({ci_text(nt_vs_full)}). Üç tohuma bakınca bu tutarlı değil: "
        f"mevcut model {seeds_of('lgbm')}, zaman bilgisiz model {seeds_of('lgbm_no_time')} (tohum 7 / 42 / 123). "
        "Bootstrap güven aralığı test hastalarının rastgeleliğini ölçer, eğitimin rastgeleliğini ölçmez; ikisine "
        "birden bakmak gerekiyor.",
        "",
        "## Ne anlama geliyor?",
        "",
        f"Kısayolsuz eğitim **aynı hastanede küçük bir bedelle** yapılabiliyor, ama **başka hastaneye taşınmayı "
        f"düzeltmiyor**: B'nin ilk 48 saatinde dört sürümün tohum ortalamaları "
        f"{f(min(m('external', v) for v in VARIANTS))}–{f(max(m('external', v) for v in VARIANTS))} aralığında, "
        f"SIRS {f(sirs_ext)}. Yani B'deki zorluğun asıl kaynağı muhtemelen kayıt uzunluğu kısayolu değil, iki "
        "hastane arasındaki fark (hasta profili, ölçüm alışkanlıkları; örneğin EtCO2 A'da hiç ölçülmemiş). Bu "
        "olumsuz sonuç bir sonraki yönü netleştiriyor: başka hastaneye taşınabilirlik için kısayolu kaldırmak "
        "yetmiyor; yeni hastanenin az miktarda verisiyle eşik ya da model ayarı (alan uyarlaması) denenmeli.",
        "",
        f"Yine de **ilk 48 saatle eğitilen model** gerçek kullanım için daha savunulabilir bir aday: iç testte mevcut "
        f"modelle aynı sonucu veriyor ({f(m('internal', 'lgbm_h48'))} ve {f(m('internal', 'lgbm'))}), ama kayıtta "
        "neredeyse sadece sepsis hastalarının kaldığı ileri saatleri hiç görmediği için kısayolu öğrenemiyor ve "
        "zamana daha az yaslanıyor (bulgu 4). Zaman bilgisini tamamen çıkarmak ise iç testte ~"
        f"{f(m('internal', 'lgbm_h48') - m('internal', 'lgbm_h48_no_time'))} puan daha kaybettiriyor.",
        "",
    ]
    out = REPORTS_DIR / "10_kisayolsuz_egitim.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[-9:]))


if __name__ == "__main__":
    main()
