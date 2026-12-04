"""30_unit_thresholds.py çıktılarından "ünite bazında alarm eşiği" raporunu ve grafiğini üretir.

Grafik iki dilde (README için) üretilir; Türkçe sürümü rapor da kullanır:
  unit_thresholds.png   B'nin test yarısında, eşik kuralına göre ünitelerdeki yanlış alarm ve utility (3 tohum)

Çıktı: reports/14_unite_esikleri.md, reports/figures/readme/{,tr/}unit_thresholds.png
Çalıştırma:  python scripts/31_report_unit_thresholds.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sepsisai.config import FIGURES_DIR, REPORTS_DIR

RESULTS_DIR = REPORTS_DIR / "results"
OUT_DIRS = {"en": FIGURES_DIR / "readme", "tr": FIGURES_DIR / "readme" / "tr"}
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
UNIT_COLORS = {"micu": "#eb6834", "sicu": "#2a78d6", "unknown": "#3a9e6f"}
UNITS = ["micu", "sicu", "unknown"]
EXT = ["global_A", "unit_A", "equal_A", "global_B", "unit_B", "equal_B"]
INT = ["global", "unit", "equal"]


def tr_num(v, d=3) -> str:
    return f"{v:.{d}f}".replace(".", ",").replace("-", "−")


def en_num(v, d=3) -> str:
    return f"{v:.{d}f}".replace("-", "−")


TEXT = {
    "en": {
        "num": en_num, "pct": lambda v: f"{v:.0f}%",
        "units": {"micu": "Medical ICU", "sicu": "Surgical ICU", "unknown": "Unit not recorded"},
        "strategies": {"global_A": "One threshold", "unit_A": "Per-unit thresholds", "equal_A": "Equal false alarms",
                       "global_B": "One threshold", "unit_B": "Per-unit thresholds", "equal_B": "Equal false alarms"},
        "groups": {"A": "chosen on hospital A", "B": "chosen on 10,000 hospital-B patients"},
        "title": "Hospital B: one alarm threshold vs. one per ICU unit (same hospital-A model)",
        "fa": "Non-septic patients with ≥ 1 alarm", "u": "Utility (complete records)", "overall": "All patients",
        "note": "Mean of 3 seeds · evaluated on the held-out half of hospital B (10,000 patients)",
    },
    "tr": {
        "num": tr_num, "pct": lambda v: f"%{v:.0f}",
        "units": {"micu": "Dahili YBÜ", "sicu": "Cerrahi YBÜ", "unknown": "Ünite kayıtlı değil"},
        "strategies": {"global_A": "Tek eşik", "unit_A": "Ünite bazında eşik", "equal_A": "Eşit yanlış alarm",
                       "global_B": "Tek eşik", "unit_B": "Ünite bazında eşik", "equal_B": "Eşit yanlış alarm"},
        "groups": {"A": "A hastanesinde seçildi", "B": "B'nin 10.000 hastasında seçildi"},
        "title": "B hastanesi: tek alarm eşiği mi, her üniteye ayrı eşik mi? (aynı A modeli)",
        "fa": "En az bir alarm alan sepsis olmayan hasta", "u": "Utility (tam kayıt)", "overall": "Tüm hastalar",
        "note": "3 tohumun ortalaması · B'nin ayrılmış test yarısında (10.000 hasta)",
    },
}


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """A'da seçilen eşikler ve B'nin tüm havuzunda (N = 10.000) seçilen eşikler."""
    return rows[(rows["setup"] == "external") & (rows["n"].isna() | (rows["n"] == rows["n"].max()))]


def figure(lang: str, rows: pd.DataFrame) -> None:
    t = TEXT[lang]
    mean = main_rows(rows).groupby("strategy").mean(numeric_only=True).reindex(EXT)
    y = np.array([0, 1, 2, 3.6, 4.6, 5.6])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), facecolor=SURFACE, sharey=True)
    for ax, key, xlabel in [(axes[0], "false_alarm", t["fa"]), (axes[1], "utility", t["u"])]:
        style(ax)
        vals = mean[[f"{key}_{u}" for u in UNITS]].to_numpy()
        ax.hlines(y, vals.min(1), vals.max(1), color=AXIS, lw=2.2, zorder=1)
        for i, u in enumerate(UNITS):
            ax.plot(vals[:, i], y, "o", ms=8.5, color=UNIT_COLORS[u], mec=SURFACE, mew=1, zorder=3,
                    label=t["units"][u])
        if key == "utility":
            ax.plot(mean["utility"], y, "D", ms=6.5, color=INK, mec=SURFACE, mew=1, zorder=4, label=t["overall"])
        ax.set_xlabel(xlabel, fontsize=9.5, color=INK_2)
    axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: t["pct"](v)))
    axes[1].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: t["num"](v, 2)))
    axes[0].set_yticks(y, [t["strategies"][s] for s in EXT])
    axes[0].set_ylim(y.max() + 0.6, -0.9)
    for yy, g in [(-0.65, "A"), (2.95, "B")]:
        axes[0].text(0, yy, t["groups"][g], transform=axes[0].get_yaxis_transform(), fontsize=8.5,
                     color=INK_2, style="italic", ha="right")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=9)
    fig.suptitle(t["title"], fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.99, 0.955, t["note"], fontsize=7.8, color=MUTED, ha="right")
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    OUT_DIRS[lang].mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIRS[lang] / "unit_thresholds.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def f(v, d=3) -> str:
    return tr_num(v, d)


def ci_txt(v, lo, hi, d=3) -> str:
    return f"{f(v, d)} [{f(lo, d)}, {f(hi, d)}]"


def diff_txt(c) -> str:
    return f"{'+' if c['fark'] > 0 else ''}{f(c['fark'])} [{f(c['alt_%95'])}, {f(c['üst_%95'])}]"


def verdict(lo, hi) -> str:
    return "anlamlı şekilde daha iyi" if lo > 0 else "anlamlı şekilde daha kötü" if hi < 0 else "ayırt edilemiyor"


NAMES = {"global": "Tek eşik", "unit": "Ünite bazında eşik", "equal": "Eşit yanlış alarm",
         "global_A": "Tek eşik (A)", "unit_A": "Ünite bazında eşik (A)", "equal_A": "Eşit yanlış alarm (A)",
         "global_B": "Tek eşik (B)", "unit_B": "Ünite bazında eşik (B)", "equal_B": "Eşit yanlış alarm (B)"}
UNIT_TR = TEXT["tr"]["units"]


def main() -> None:
    r = json.loads((RESULTS_DIR / "14_unit_thresholds.json").read_text(encoding="utf-8"))
    rows = pd.DataFrame(r["rows"])
    iv, cmp_ = pd.DataFrame(r["intervals"]), pd.DataFrame(r["comparisons"])
    uci, gaps = pd.DataFrame(r["unit_intervals"]), pd.DataFrame(r["unit_gaps"])
    for lang in ["en", "tr"]:
        figure(lang, rows)

    def strategy_table(d: pd.DataFrame, order: list[str]) -> str:
        g = d.groupby("strategy")
        mean, std = g.mean(numeric_only=True).reindex(order), g.std(numeric_only=True).reindex(order)
        out = []
        for s in order:
            a = mean.loc[s]
            row = {"eşik kuralı": NAMES[s], "utility": f"{f(a['utility'])} ± {f(std.loc[s, 'utility'])}",
                   "zamanında yakalanan": f"%{f(a['timely_%'], 0)}"}
            for u in UNITS:
                row[f"yanlış alarm: {UNIT_TR[u]}"] = f"%{f(a[f'false_alarm_{u}'], 0)}"
            row["yanlış alarm farkı (en çok − en az)"] = f"{f(a['false_alarm_spread'], 0)} puan"
            for u in UNITS:
                row[f"utility: {UNIT_TR[u]}"] = f(a[f"utility_{u}"])
            out.append(row)
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def n_table() -> str:
        d = rows[(rows["setup"] == "external") & rows["n"].notna()]
        g = d.groupby(["n", "strategy"])
        m, s = g.mean(numeric_only=True), g.std(numeric_only=True)
        out = []
        for n in r["sample_sizes"]:
            row = {"B hastası (N)": f"{n:,}".replace(",", ".")}
            for k in ["global_B", "unit_B", "equal_B"]:
                row[f"utility: {NAMES[k]}"] = f"{f(m.loc[(n, k), 'utility'])} ± {f(s.loc[(n, k), 'utility'])}"
            for k in ["global_B", "unit_B", "equal_B"]:
                row[f"YA farkı: {NAMES[k]}"] = f"{f(m.loc[(n, k), 'false_alarm_spread'], 0)} puan"
            out.append(row)
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def threshold_table() -> str:
        d = rows[(rows["seed"] == r["seeds"][0]) & (rows["n"].isna() | (rows["n"] == max(r["sample_sizes"])))]
        out = []
        for x in d.to_dict("records"):
            out.append({"düzen": "iç test" if x["setup"] == "internal" else "A → B", "eşik kuralı": NAMES[x["strategy"]],
                        **{UNIT_TR[u]: f(x[f"threshold_{u}"]) for u in UNITS}})
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def ci_table(setup: str, order: list[str]) -> str:
        i = iv[iv["setup"] == setup].set_index("strategy").reindex(order)
        out = [{"eşik kuralı": NAMES[k], "utility [%95 GA]": ci_txt(x["utility"], x["alt_%95"], x["üst_%95"])}
               for k, x in i.iterrows()]
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def cmp_table(setup: str) -> str:
        c = cmp_[cmp_["setup"] == setup]
        out = [{"karşılaştırma": f"{NAMES[x['a']]} − {NAMES[x['b']]}", "fark [%95 GA]": diff_txt(x),
                "sonuç": verdict(x["alt_%95"], x["üst_%95"])} for x in c.to_dict("records")]
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    def gap_table() -> str:
        out = []
        for g in gaps.to_dict("records"):
            out.append({"düzen": "iç test" if g["setup"] == "internal" else "A → B", "eşik kuralı": NAMES[g["strategy"]],
                        "en iyi − en kötü ünite": f"{UNIT_TR[g['best']]} − {UNIT_TR[g['worst']]}",
                        "fark [%95 GA]": ci_txt(g["diff"], g["lo"], g["hi"]),
                        "sonuç": "anlamlı" if g["lo"] > 0 else "ayırt edilemiyor"})
        return pd.DataFrame(out).to_markdown(index=False, disable_numparse=True)

    tp, up = r["test_patients"], r["unit_patients"]
    lines = [
        "# 14. Ünite Bazında Alarm Eşiği",
        "",
        "## Soru",
        "",
        "12. aşamada A'da eğitilen model, B hastanesinde dahili yoğun bakım hastalarına aynı AUROC'la çok daha fazla "
        "yanlış alarm veriyordu. 13. aşama, ünite alanlarını modelden çıkarmanın bu farkı kapatmadığını, alarmları "
        "üniteler arasında yer değiştirdiğini gösterdi. Geriye kalan açıklama, bütün ünitelere **tek bir alarm "
        "eşiği** uygulanması. Bu aşamanın sorusu: **Model aynı kalırken her yoğun bakım tipine ayrı eşik seçmek alarm "
        "yükünü dengeler mi, utility'yi artırır mı, ve bunun için ne kadar yerel veri gerekir?**",
        "",
        "## Yöntem",
        "",
        "- Model değişmez (ana LightGBM, 194 özellik); sadece alarm eşiği değişir. Üç eşik kuralı:",
        "  - **Tek eşik:** bugünkü durum; utility'yi en yüksek yapan tek eşik.",
        "  - **Ünite bazında eşik:** dahili YBÜ, cerrahi YBÜ ve ünitesi kayıtlı olmayanlar için utility'yi en yüksek "
        "yapan ayrı eşikler. Ham utility hastalar üzerinde toplandığı için bu, toplam utility'yi de en yüksek yapar. "
        "Seçim verisinde 10'dan az sepsis hastası olan ünite tek eşiği alır.",
        "  - **Eşit yanlış alarm:** her ünitede sepsis olmayan hastaların yanlış alarm oranını, tek eşiğin genel "
        "oranına eşitleyen eşikler. Utility'yi değil, alarm yükünün eşitliğini hedefler.",
        "- Eşiğin seçildiği veri:",
        "  - **İç test:** iç doğrulama seti (iki hastane) → iç test seti.",
        "  - **A → B, (A):** A'nın doğrulama seti; B'den hiç veri kullanılmaz.",
        "  - **A → B, (B):** B'nin uyarlama havuzundan N hasta (11. aşamanın bölmesi ve aynı örnekleri: N = 1.000, "
        "2.500 ve 5.000 için 5 tekrar, 10.000 = havuzun tamamı).",
        f"- Değerlendirme: iç test ({tp['internal']:,} hasta) ve B'nin ayrılmış test yarısı ({tp['external']:,} "
        f"hasta; dahili YBÜ {up['external']['micu']:,}, cerrahi YBÜ {up['external']['sicu']:,}, ünite kayıtlı değil "
        f"{up['external']['unknown']:,}). Hepsi tam kayıtta.".replace(",", "."),
        f"- Her şey {len(r['seeds'])} tohumla ({', '.join(map(str, r['seeds']))}) tekrarlandı. Tohum 42'de "
        f"stratejiler hasta bazlı eşleştirilmiş bootstrap ({r['n_boot']} çekiliş) ile karşılaştırıldı; en iyi ve en "
        "kötü ünite arasındaki farkın güven aralığı bağımsız bootstrap'lerin farkıyla hesaplandı.",
        "",
        "## Sonuçlar",
        "",
        "![](figures/readme/tr/unit_thresholds.png)",
        "",
        "### A → B (3 tohumun ortalaması ± std; B'de seçilen eşikler N = 10.000)",
        "",
        strategy_table(main_rows(rows), EXT),
        "",
        "### İç test (3 tohumun ortalaması ± std)",
        "",
        strategy_table(rows[rows["setup"] == "internal"], INT),
        "",
        "### B'de yerel örnek büyüklüğüne göre (3 tohum × tekrarların ortalaması ± std)",
        "",
        "YA farkı: en çok ve en az yanlış alarm alan ünite arasındaki fark (yüzde puanı).",
        "",
        n_table(),
        "",
        "### Seçilen eşikler (tohum 42)",
        "",
        threshold_table(),
        "",
        "### Tohum 42: güven aralıkları ve eşleştirilmiş farklar",
        "",
        "**A → B**",
        "",
        ci_table("external", EXT),
        "",
        cmp_table("external"),
        "",
        "**İç test**",
        "",
        ci_table("internal", INT),
        "",
        cmp_table("internal"),
        "",
        "### En iyi ve en kötü ünite arasındaki utility farkı (tohum 42)",
        "",
        gap_table(),
        "",
    ]
    text = "\n".join(lines) + findings(r, rows, cmp_, gaps)
    (REPORTS_DIR / "14_unite_esikleri.md").write_text(text, encoding="utf-8")
    print(f"Rapor: {REPORTS_DIR / '14_unite_esikleri.md'}")


def findings(r, rows, cmp_, gaps) -> str:
    """Bulgular ve yorum: sayılar sonuç dosyasından okunur."""
    ext = main_rows(rows)
    m = ext.groupby("strategy").mean(numeric_only=True)
    mi = rows[rows["setup"] == "internal"].groupby("strategy").mean(numeric_only=True)
    per_seed = ext.pivot_table(index="seed", columns="strategy", values="utility")
    eq_gain = per_seed["equal_B"] - per_seed["global_B"]
    nb = rows[(rows["setup"] == "external") & rows["n"].notna()].groupby(["n", "strategy"]).mean(numeric_only=True)
    n_min = min(r["sample_sizes"])
    n_tr = f"{n_min:,}".replace(",", ".")
    c = lambda setup, a, b: cmp_.query("setup == @setup and a == @a and b == @b").iloc[0]  # noqa: E731
    gp = lambda setup, s: gaps.query("setup == @setup and strategy == @s").iloc[0]  # noqa: E731
    pct = lambda v: f"%{f(v, 0)}"  # noqa: E731
    fa = lambda s: " / ".join(pct(m.loc[s, f"false_alarm_{u}"]) for u in UNITS)  # noqa: E731
    lines = [
        "## Bulgular",
        "",
        "Yanlış alarm oranları dahili YBÜ / cerrahi YBÜ / ünite kayıtlı değil sırasıyla verilmiştir.",
        "",
        f"1. **Utility'yi en yüksek yapan ünite eşikleri hiçbir düzende işe yaramıyor.** İç testte "
        f"{diff_txt(c('internal', 'unit', 'global'))}, B'de A'nın eşikleriyle {diff_txt(c('external', 'unit_A', 'global_A'))}, "
        f"B'nin kendi verisiyle {diff_txt(c('external', 'unit_B', 'global_B'))} (tohum 42; hepsi ayırt edilemiyor). "
        f"Küçük örnekte zararlı: N = {n_tr} B hastasıyla utility {f(nb.loc[(n_min, 'unit_B'), 'utility'])}, tek eşikle "
        f"{f(nb.loc[(n_min, 'global_B'), 'utility'])}. Alarm yükünü de dengelemiyor: üniteler arası yanlış alarm farkı "
        f"{f(m.loc['global_B', 'false_alarm_spread'], 0)} puandan {f(m.loc['unit_B', 'false_alarm_spread'], 0)} puana "
        "çıkıyor. Utility ölçütü yanlış alarmı az cezalandırdığı için, onu en yüksek yapan eşik yükü eşitlemeye "
        "çalışmıyor; ünite başına daha az veriyle seçildiği için de gürültülü.",
        f"2. **\"Eşit yanlış alarm\" kuralı, yerel veriyle hem dengeliyor hem biraz iyileştiriyor.** B'nin verisiyle "
        f"seçildiğinde yanlış alarmlar {fa('global_B')} → {fa('equal_B')}; fark {f(m.loc['global_B', 'false_alarm_spread'], 0)} "
        f"puandan {f(m.loc['equal_B', 'false_alarm_spread'], 0)} puana iniyor. Genel yanlış alarm oranı "
        f"({pct(m.loc['global_B', 'false_alarm_%'])} → {pct(m.loc['equal_B', 'false_alarm_%'])}) ve zamanında yakalama "
        f"({pct(m.loc['global_B', 'timely_%'])} → {pct(m.loc['equal_B', 'timely_%'])}) neredeyse aynı kalırken utility "
        f"{f(m.loc['global_B', 'utility'])} → {f(m.loc['equal_B', 'utility'])} (3 tohum ortalaması). Tohum 42'de fark "
        f"{diff_txt(c('external', 'equal_B', 'global_B'))} (anlamlı); üç tohumun hepsinde artış var "
        f"({', '.join('+' + f(v) for v in eq_gain)}). N = {n_tr} B hastası bile yetiyor: yanlış alarm farkı "
        f"{f(nb.loc[(n_min, 'equal_B'), 'false_alarm_spread'], 0)} puan, utility {f(nb.loc[(n_min, 'equal_B'), 'utility'])} "
        f"(tek eşikle {f(nb.loc[(n_min, 'global_B'), 'utility'])}).",
        f"3. **Aynı kural A'nın verisiyle seçilirse ters tepiyor.** A'da eşitlenen eşikler B'de yanlış alarmları "
        f"{fa('equal_A')} yapıyor; cerrahi YBÜ'de alarm yükü ikiye katlanıyor, utility {f(m.loc['global_A', 'utility'])} → "
        f"{f(m.loc['equal_A', 'utility'])}. Ünitelerin skor dağılımı hastaneden hastaneye değişiyor; eşitleme mutlaka "
        "yerel veriyle yapılmalı.",
        f"4. **Ünitelerin utility farkı kapanmıyor.** Eşit yanlış alarmla dahili YBÜ'nün utility'si "
        f"{f(m.loc['global_B', 'utility_micu'])} → {f(m.loc['equal_B', 'utility_micu'])} artıyor, ama ünitesi kayıtlı "
        f"olmayanlar da {f(m.loc['global_B', 'utility_unknown'])} → {f(m.loc['equal_B', 'utility_unknown'])} artıyor. "
        f"Tohum 42'de en iyi ve en kötü ünite arasındaki fark "
        f"{ci_txt(gp('external', 'global_B')['diff'], gp('external', 'global_B')['lo'], gp('external', 'global_B')['hi'])} → "
        f"{ci_txt(gp('external', 'equal_B')['diff'], gp('external', 'equal_B')['lo'], gp('external', 'equal_B')['hi'])}. "
        "Dahili YBÜ'de sepsis daha zor yakalanıyor (aynı yanlış alarm oranında zamanında yakalama "
        f"{pct(m.loc['equal_B', 'timely_micu'])}, diğerlerinde {pct(m.loc['equal_B', 'timely_sicu'])} ve "
        f"{pct(m.loc['equal_B', 'timely_unknown'])}); bu fark eşikle değil, ancak daha iyi bir modelle kapanabilir.",
        f"5. **Kendi hastanesinde tek eşik yeterli.** İç testte eşit yanlış alarm kuralı utility'yi "
        f"{diff_txt(c('internal', 'equal', 'global'))} düşürüyor (anlamlı); yanlış alarm farkı "
        f"{f(mi.loc['global', 'false_alarm_spread'], 0)} puandan {f(mi.loc['equal', 'false_alarm_spread'], 0)} puana iniyor. "
        "Yani eşitlik, eğitim hastanesinde küçük bir bedelle, yeni hastanede ise bedelsiz alınıyor.",
        "",
        "## Ne anlama geliyor?",
        "",
        "- **13. aşamanın tahmini doğrulandı, ama beklenen yoldan değil.** Alarm yükünün ünitelere dengesiz dağılması "
        "gerçekten tek eşikten geliyor ve ünite bazında eşikle düzeltilebiliyor. Ama utility'yi en yüksek yapmaya "
        "çalışan eşik bunu yapmıyor; işe yarayan, hedefi doğrudan \"her ünitede aynı yanlış alarm oranı\" koyan kural.",
        "- **Seçim verisinde en iyi olan, testte en iyi değil.** Ünite bazında utility'yi en yüksek yapan eşikler, "
        "seçildikleri örnekte tanım gereği en iyisi; ama yeni hastalarda eşit yanlış alarm kuralından kötü. Utility "
        "eşiğe göre düz ve gürültülü bir eğri; sepsis olmayan hastaların skor dağılımına bağlanan kural ise daha "
        "kararlı. Bu, bir tür düzenlileştirme gibi çalışıyor.",
        "- **Pratik öneri:** Yeni bir hastanede ~1.000 yerel hastayla, her yoğun bakım tipinde yanlış alarm oranını "
        "eşitleyen eşikler seçilebilir. Bu, 11. aşamadaki ince ayar (~5.000 hasta) ve 12. aşamadaki yeniden "
        "kalibrasyonla birlikte uygulanabilecek ucuz bir adım. Ünitesi kayıtlı olmayan hasta, \"ünite kayıtlı "
        "değil\" grubunun eşiğini alır. (Panel şimdilik tek eşik kullanıyor.)",
        "- **Sınır:** Eşik, ünitelerin farklı zorluğunu düzeltmiyor. Dahili YBÜ'de sepsisi daha erken yakalamak için "
        "model tarafında bir iyileştirme gerekiyor.",
        "",
        "**Sınırlılıklar:** Sadece LightGBM ve sadece tam kayıt incelendi; ilk 48 saatte B'de model SIRS'ten iyi "
        "olmadığı için (9. aşama) eşik oyunları anlamlı değil. Eşitlenen hedef, tek eşiğin genel yanlış alarm oranı; "
        "başka hedefler denenmedi. Utility farkları küçük (~0,01) ve birden çok karşılaştırma yapıldı; sonuç üç "
        "tohumda ve dört örnek büyüklüğünde tutarlı olduğu için güvenilir görünüyor. \"Ünite kayıtlı değil\" bir "
        "yoğun bakım tipi değil, bir kayıt durumu; gerçek kullanımda bu grubun bileşimi hastaneye göre değişir.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
