"""21_hospital_adaptation.py çıktılarından "hastaneye uyarlama" raporunu ve grafiğini üretir.

Çıktı: reports/11_hastaneye_uyarlama.md, reports/figures/uyarlama.png
Çalıştırma:  python scripts/22_report_adaptation.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sepsisai.config import FIGURES_DIR, REPORTS_DIR

RESULTS_DIR = REPORTS_DIR / "results"
NAMES = {"no_adapt": "Uyarlama yok (A eşiği)", "threshold": "Sadece eşik (B'de seçildi)",
         "finetune": "İnce ayar (A modeli + B verisi)", "b_only": "Sadece B modeli", "sirs": "SIRS (eşik B'de seçildi)"}
STRATEGIES = list(NAMES)
COLORS = {"no_adapt": "#898781", "threshold": "#eb6834", "finetune": "#2a78d6", "b_only": "#1baf7a",
          "sirs": "#e87ba4"}
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def f(v, d=3) -> str:
    return f"{v:.{d}f}".replace(".", ",").replace("-", "−")


def n_label(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def verdict(c) -> str:
    if c["alt_%95"] > 0:
        return "anlamlı şekilde daha iyi"
    if c["üst_%95"] < 0:
        return "anlamlı şekilde daha kötü"
    return "ayırt edilemiyor"


def ci_text(c) -> str:
    return f"{'+' if c['fark'] > 0 else ''}{f(c['fark'])} [{f(c['alt_%95'])}, {f(c['üst_%95'])}]"


def figure(agg: pd.DataFrame, sizes: list[int]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), facecolor=SURFACE)
    for ax, metric, ylabel in [(axes[0], "utility", "Normalize utility (B test, ilk 48 sa)"),
                               (axes[1], "auroc", "AUROC (B test, ilk 48 sa)")]:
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
        ax.set_xlabel("B hastanesinden kullanılan hasta sayısı (log ölçek)", fontsize=9.5, color=INK_2)
        ax.set_ylabel(ylabel, fontsize=9.5, color=INK_2)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f(v, 2)))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.04), ncol=5, frameon=False, fontsize=8.5)
    fig.suptitle("Hastaneye uyarlama: B'den ne kadar veri gerekiyor? (çizgi: 5 tekrarın ortalaması, bant: ±1 std)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.5, 0.005, "AUROC'ta \"uyarlama yok\" ve \"sadece eşik\" aynı (model değişmiyor)", fontsize=8,
             color=MUTED, ha="center")
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(FIGURES_DIR / "uyarlama.png", dpi=150, facecolor=SURFACE)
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
        "B'den kullanılan hasta": [n_label(n) for n in sizes],
        "örnekteki sepsis hastası (ortalama, en az–en çok)": [
            f"{septic.loc[n, 'mean']:.0f} ({septic.loc[n, 'min']}–{septic.loc[n, 'max']})" for n in sizes],
    }).to_markdown(index=False, disable_numparse=True)  # "1.000" sayıya çevrilmesin

    def ci_table(n: int) -> str:
        t = iv[iv["n"] == n].set_index("strategy").reindex(STRATEGIES)
        return pd.DataFrame({"utility [%95 GA]": [f"{f(a)} [{f(b)}, {f(c)}]" for a, b, c in
                                                  zip(t["utility"], t["alt_%95"], t["üst_%95"])]},
                            index=[NAMES[s] for s in STRATEGIES]).to_markdown()

    def cmp_table(n: int) -> str:
        c = cmp_[cmp_["n"] == n]
        return pd.DataFrame([{"karşılaştırma": f"{NAMES[x['a']]} − {NAMES[x['b']]}", "fark [%95 GA]": ci_text(x),
                              "sonuç": verdict(x)} for x in c.to_dict("records")]).to_markdown(index=False)

    lines = [
        "# 11. Hastaneye Uyarlama",
        "",
        "## Soru",
        "",
        "10. aşama, kısayolu kaldırmanın başka hastaneye taşınmayı düzeltmediğini gösterdi: A'da eğitilen modeller "
        "B hastanesinin ilk 48 saatinde klinik kural (SIRS) seviyesinde kaldı. Bu aşamanın sorusu: **B'den az "
        "miktarda veri toplanırsa model ne kadar iyileşir, ve kaç hasta yeterli olur?**",
        "",
        "## Yöntem",
        "",
        f"- B'nin 20.000 hastası, sepsis oranı korunarak ikiye ayrıldı: **uyarlama havuzu** (10.000) ve "
        f"**B test seti** ({n_label(r['test_patients'])} hasta, ilk 48 saatte {r['test_septic_patients']} sepsis "
        "hastası). Test setine hiçbir uyarlama adımında dokunulmadı (`splits/hospital_b_adaptation.csv`).",
        f"- Havuzdan {', '.join(n_label(n) for n in sizes)} hastalık örnekler çekildi; her büyüklük "
        f"{r['repeats']} kez farklı hastalarla tekrarlandı.",
        "- Başlangıç modeli: 10. aşamanın \"ilk 48 sa ile eğitim\" LightGBM'i (A'da eğitildi).",
        f"- Tüm eğitim, eşik seçimi ve değerlendirme her hastanın ilk {r['horizon']} saatinde yapıldı.",
        "",
        "| Strateji | Ne yapılıyor |",
        "|---|---|",
        "| Uyarlama yok | A modeli, A'nın doğrulama setinde seçilen eşikle (bugünkü durum) |",
        "| Sadece eşik | Aynı A modeli; eşik B örneğinin tamamında yeniden seçiliyor. Model değişmiyor |",
        "| İnce ayar | A modeline, B örneğinin %70'iyle 100 yeni ağaç ekleniyor (öğrenme oranı 0,02); eşik kalan %30'da |",
        "| Sadece B modeli | A unutulur; B örneğinin %70'iyle sıfırdan model; eşik kalan %30'da |",
        "| SIRS | Klinik kural; eşik B örneğinin tamamında seçiliyor |",
        "",
        "Örneklerdeki sepsis hastası sayısı (küçük örneklerde çok az olduğuna dikkat):",
        "",
        septic_tbl,
        "",
        "## Sonuçlar",
        "",
        "![](figures/uyarlama.png)",
        "",
        "### Utility (5 tekrarın ortalaması ± std)",
        "",
        mean_std_table("utility"),
        "",
        "### AUROC (5 tekrarın ortalaması ± std)",
        "",
        mean_std_table("auroc"),
        "",
    ]
    for n in sorted(iv["n"].unique()):
        lines += [f"### {n_label(int(n))} hasta ile: güven aralıkları ve karşılaştırmalar (ilk tekrar)", "",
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
        "## Bulgular",
        "",
        f"1. **Sadece eşiği değiştirmek işe yaramıyor.** Ne kadar veri olursa olsun B'de seçilen eşik "
        f"{f(min(th_vals))}–{f(max(th_vals))} arasında kalıyor; uyarlama yapmadan {f(u('no_adapt', small))}. "
        f"Sorun eşikte değil, modelin hastaları sıralamasında: A modelinin AUROC'u B'de {f(a('no_adapt', small))}.",
        f"2. **İnce ayar yeterli veriyle güçlü ve güvenilir.** {n_label(reliable)} hastadan itibaren tekrarlar "
        f"arasında tutarlı: {f(u('finetune', reliable))} ± {f(u('finetune', reliable, 'std'))}. "
        f"{n_label(big)} hastayla {f(u('finetune', big))} ± {f(u('finetune', big, 'std'))}; ilk tekrarda uyarlama "
        f"yapmamaya göre fark {ci_text(ft_big)} ({verdict(ft_big)}). Bu, aynı modelin kendi hastanesinde (A → A) "
        "aldığı skoru (0,149) geçiyor.",
        f"3. **Küçük örneklerde sonuç şansa bağlı.** {n_label(small)}–{n_label(sizes[3])} hastada ince ayarın "
        f"standart sapması {f(min(u('finetune', n, 'std') for n in sizes[:4]))}–"
        f"{f(max(u('finetune', n, 'std') for n in sizes[:4]))}; bazı tekrarlarda uyarlamasız modelin bile altına "
        "düşüyor. Örnekte çok az sepsis hastası olduğu için (bkz. tablo) eşik güvenilir seçilemiyor.",
        f"4. **Model küçük veriyle de iyileşiyor; zor olan eşik seçimi.** İnce ayarın AUROC'u {n_label(small)} "
        f"hastayla bile {f(a('no_adapt', small))} → {f(a('finetune', small))} artıyor ve veri arttıkça düzenli "
        f"olarak yükselerek {n_label(big)} hastada {f(a('finetune', big))} oluyor. Utility'deki büyük dalgalanmanın "
        "muhtemel sebebi, az sayıda sepsis hastasıyla seçilen eşik (eşik, örneğin %30'unda seçiliyor).",
        f"5. **A'nın bilgisi işe yarıyor.** İnce ayar, sıfırdan eğitilen B modelini her büyüklükte geçiyor; "
        f"{n_label(big)} hastada {f(u('finetune', big))} ve {f(u('b_only', big))} (Sadece B − İnce ayar = "
        f"{ci_text(ft_vs_b_big)}, {verdict(ft_vs_b_big)}). Küçük örneklerde sıfırdan model, uyarlamasız A "
        "modelinden bile kötü.",
        f"6. **Klinik kural uyarlanınca da değişmiyor.** SIRS'in eşiği B'de seçildiğinde bile utility "
        f"{f(u('sirs', small))}–{f(u('sirs', big))}.",
        "",
        "## Ne anlama geliyor?",
        "",
        f"Yeni bir hastanede bu model **olduğu gibi kullanılamaz**: klinik kural seviyesinde kalır ve sadece alarm "
        "eşiğini ayarlamak bunu düzeltmez. Ama **A modeli, yeni hastanenin verisiyle ince ayarlanınca** başarı "
        f"belirgin şekilde artıyor ve {n_label(big)} hastayla kendi hastanesindeki seviyeyi geçiyor. Pratik çıkarım: "
        f"güvenilir bir uyarlama için yeni hastaneden yaklaşık **{n_label(reliable)} yoğun bakım hastası** "
        f"(bu veri setinde ~{septic_reliable} sepsis hastası) gerekiyor; daha azında sonuç şansa bağlı.",
        "",
        "**Sınırlılıklar ve sonraki adımlar:**",
        "",
        "- İnce ayar ayarları (100 ağaç, öğrenme oranı 0,02) sabit tutuldu; küçük örnekler için daha temkinli "
        "ayarlar ya da eşiği daha fazla hastayla seçmek (ör. çapraz doğrulama) küçük örneklerdeki dalgalanmayı "
        "azaltabilir.",
        "- Sadece bir yeni hastane (B) test edildi; bulgunun başka hastanelerde de geçerli olup olmadığı bilinmiyor.",
        "- Gerçek kullanımda uyarlama verisi zaman içinde birikir; sürekli güncellenen bir model ayrıca incelenmeli.",
        "",
    ]

    out = REPORTS_DIR / "11_hastaneye_uyarlama.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(mean_std_table("utility"))
    print()
    print(mean_std_table("auroc"))
    for n in sorted(iv["n"].unique()):
        print(f"\n== N={n}")
        print(cmp_table(n))


if __name__ == "__main__":
    main()
