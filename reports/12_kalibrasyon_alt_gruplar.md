# 12. Kalibrasyon ve Alt Gruplar

## Soru

Önceki aşamalar modelin hastaları ne kadar iyi **sıraladığını** (AUROC) ve alarmların zamanlamasını (utility) ölçtü. Bu aşama iki soruyu soruyor:

1. **Kalibrasyon:** Model "%10 risk" dediğinde gerçekten %10 mu? Bir klinisyen sayıyı okuyacaksa ve alarm eşiği başka bir hastaneye taşınacaksa bu önemli. 2. aşamada eşiklerin hastaneden hastaneye taşınmadığı, 11. aşamada da B'de eşiği yeniden seçmenin işe yaramadığı görülmüştü; acaba sebep kalibrasyon mu?
2. **Alt gruplar:** Model yaşlılarda, kadınlarda ya da cerrahi yoğun bakımda daha mı kötü çalışıyor?

## Yöntem

**Kalibrasyon.** Ana model (LightGBM, tam kayıtla eğitim) ve kısayola dayanamayan model (10. aşamanın "ilk 48 sa ile eğitim" LightGBM'i); iç test, A → A ve A → B. Ölçüler saat bazında:

| Ölçü | Anlamı | İdeal |
|---|---|---|
| E/O | Ortalama tahmin ÷ gözlenen oran | 1 (>1: riski abartıyor) |
| CITL | Eğim 1'e sabitken log-odds kayması (calibration-in-the-large) | 0 (<0: abartıyor) |
| Eğim | y ~ a + b·logit(p) uydurmasında b | 1 (<1: tahminler fazla uç) |
| Brier | Ortalama (tahmin − gerçek)² | düşük |
| ECE | Tahmine göre sıralı 20 eşit dilimde \|ortalama tahmin − gözlenen oran\| ortalaması | 0 |

E/O, CITL ve eğim için hasta bazlı bootstrap (200 çekiliş) %95 güven aralığı verildi. Kısayol nedeniyle ana sonuçlar her hastanın **ilk 48 saatinde**; tam kayıt ek olarak raporlandı.

**B'de yeniden kalibrasyon.** 11. aşamanın başlangıç modeli (A'da "ilk 48 sa" ile eğitilen LightGBM), B'nin uyarlama havuzundan 250, 1.000, 5.000 hastayla (11. aşamayla aynı örnekler, 5 tekrar) yeniden kalibre edildi. Alarm eşiği **A'da seçilen olasılık eşiği** (0,0241) olarak aynen kullanıldı; fikir şu: tahminler B'de de doğru olasılık hâline gelirse aynı olasılık eşiği B'ye taşınabilmeli. Değerlendirme, hiçbir adımda kullanılmayan B test setinde (10.000 hasta), ilk 48 saatte.

| Strateji | Ne yapılıyor |
|---|---|
| Uyarlama yok | A modeli ve A eşiği (bugünkü durum) |
| Eşiği B örneğinde yeniden seç | 11. aşamanın "sadece eşik" stratejisi |
| Platt | logit(p) üzerinde iki parametreli lojistik eşleme; A eşiği korunur |
| İzotonik | Monoton, basamaklı eşleme; A eşiği korunur |

İki yöntem de skorların sırasını değiştirmez; yani AUROC aynı kalır, değişen sadece sayının anlamı ve eşiğin nereye düştüğüdür.

**Alt gruplar.** Ana model, doğrulama setinde seçilen eşiğiyle, iç testte ve B'de. Gruplar: yaş (<45, 45–64, 65–79, 80+), cinsiyet, yoğun bakım tipi (veri setindeki Unit1 = dahili, Unit2 = cerrahi; hastaların bir kısmında kayıtlı değil) ve iç testte hastane. Her grupta utility (tam kayıt, 1000 çekiliş) ve AUROC (ilk 48 sa, kısayoldan etkilenmez; 200 çekiliş) hasta bazlı %95 güven aralığıyla. Her özellik için en iyi ve en kötü grup arasındaki farkın güven aralığı, iki grubun bağımsız bootstrap çekilişlerinin farkından hesaplandı. Medyan kalış süresi de verildi: kısayol yüzünden uzun kalan gruplarda tam kayıt utility'si şişebilir.

## Sonuçlar

### Kalibrasyon

![](figures/readme/tr/calibration.png)

**İlk 48 saat**

| test                       | model                           | gözlenen oran   | ortalama tahmin   | E/O [%95 GA]      | CITL [%95 GA]      | eğim [%95 GA]     | Brier   | ECE    | AUROC   |
|:---------------------------|:--------------------------------|:----------------|:------------------|:------------------|:-------------------|:------------------|:--------|:-------|:--------|
| İç test                    | LightGBM (tam kayıt)            | %1,19           | %1,17             | 0,98 [0,88, 1,12] | 0,02 [−0,11, 0,14] | 1,05 [0,98, 1,13] | 0,0115  | 0,0017 | 0,815   |
| İç test                    | LightGBM (ilk 48 sa ile eğitim) | %1,19           | %1,11             | 0,93 [0,83, 1,05] | 0,08 [−0,05, 0,19] | 1,00 [0,93, 1,08] | 0,0115  | 0,0017 | 0,810   |
| A → A (aynı hastane)       | LightGBM (tam kayıt)            | %1,42           | %1,18             | 0,83 [0,72, 1,00] | 0,19 [0,00, 0,35]  | 0,83 [0,73, 0,93] | 0,0138  | 0,0040 | 0,773   |
| A → A (aynı hastane)       | LightGBM (ilk 48 sa ile eğitim) | %1,42           | %1,15             | 0,81 [0,69, 0,97] | 0,22 [0,04, 0,38]  | 0,81 [0,72, 0,91] | 0,0139  | 0,0046 | 0,769   |
| A → B (görülmemiş hastane) | LightGBM (tam kayıt)            | %0,95           | %0,68             | 0,72 [0,67, 0,79] | 0,34 [0,25, 0,41]  | 0,66 [0,60, 0,73] | 0,0094  | 0,0031 | 0,683   |
| A → B (görülmemiş hastane) | LightGBM (ilk 48 sa ile eğitim) | %0,95           | %0,71             | 0,74 [0,69, 0,81] | 0,30 [0,22, 0,38]  | 0,73 [0,67, 0,79] | 0,0094  | 0,0029 | 0,701   |

**Tam kayıt**

| test                       | model                           | gözlenen oran   | ortalama tahmin   | E/O [%95 GA]      | CITL [%95 GA]        | eğim [%95 GA]     | Brier   | ECE    | AUROC   |
|:---------------------------|:--------------------------------|:----------------|:------------------|:------------------|:---------------------|:------------------|:--------|:-------|:--------|
| İç test                    | LightGBM (tam kayıt)            | %1,81           | %1,89             | 1,04 [0,93, 1,16] | −0,05 [−0,17, 0,08]  | 0,93 [0,87, 1,01] | 0,0169  | 0,0035 | 0,852   |
| İç test                    | LightGBM (ilk 48 sa ile eğitim) | %1,81           | %1,32             | 0,73 [0,67, 0,80] | 0,34 [0,24, 0,43]    | 1,01 [0,94, 1,08] | 0,0170  | 0,0054 | 0,827   |
| A → A (aynı hastane)       | LightGBM (tam kayıt)            | %2,17           | %2,08             | 0,96 [0,82, 1,12] | 0,05 [−0,13, 0,23]   | 0,75 [0,67, 0,86] | 0,0209  | 0,0078 | 0,822   |
| A → A (aynı hastane)       | LightGBM (ilk 48 sa ile eğitim) | %2,17           | %1,43             | 0,66 [0,59, 0,74] | 0,45 [0,33, 0,58]    | 0,86 [0,78, 0,94] | 0,0206  | 0,0075 | 0,793   |
| A → B (görülmemiş hastane) | LightGBM (tam kayıt)            | %1,41           | %1,76             | 1,25 [1,13, 1,39] | −0,28 [−0,43, −0,15] | 0,57 [0,53, 0,60] | 0,0157  | 0,0097 | 0,762   |
| A → B (görülmemiş hastane) | LightGBM (ilk 48 sa ile eğitim) | %1,41           | %0,77             | 0,55 [0,52, 0,58] | 0,62 [0,56, 0,68]    | 0,83 [0,79, 0,88] | 0,0138  | 0,0064 | 0,733   |

### B'de yeniden kalibrasyon

![](figures/readme/tr/recalibration.png)

Değerler 5 tekrarın ortalaması ± std (B test seti, ilk 48 saat):

| strateji                      | B'den hasta   | E/O         | eğim        | ECE             | utility        | zamanında yakalanan   | yanlış alarm alan hasta   |
|:------------------------------|:--------------|:------------|:------------|:----------------|:---------------|:----------------------|:--------------------------|
| Uyarlama yok                  | 0             | 0,76        | 0,75        | 0,0029          | 0,023          | %40                   | %23                       |
| Eşiği B örneğinde yeniden seç | 250           | 0,76 ± 0,00 | 0,75 ± 0,00 | 0,0029 ± 0,0000 | 0,011 ± 0,015  | %38                   | %24                       |
| Eşiği B örneğinde yeniden seç | 1.000         | 0,76 ± 0,00 | 0,75 ± 0,00 | 0,0029 ± 0,0000 | 0,014 ± 0,009  | %31                   | %18                       |
| Eşiği B örneğinde yeniden seç | 5.000         | 0,76 ± 0,00 | 0,75 ± 0,00 | 0,0029 ± 0,0000 | 0,022 ± 0,001  | %44                   | %26                       |
| Platt ile yeniden kalibrasyon | 250           | 1,06 ± 0,40 | 1,04 ± 0,20 | 0,0033 ± 0,0014 | −0,000 ± 0,042 | %42                   | %29                       |
| Platt ile yeniden kalibrasyon | 1.000         | 0,99 ± 0,27 | 1,24 ± 0,08 | 0,0023 ± 0,0011 | 0,019 ± 0,006  | %33                   | %19                       |
| Platt ile yeniden kalibrasyon | 5.000         | 1,04 ± 0,06 | 1,02 ± 0,06 | 0,0010 ± 0,0002 | 0,021 ± 0,002  | %45                   | %28                       |
| İzotonik yeniden kalibrasyon  | 250           | 1,06 ± 0,39 | 0,58 ± 0,27 | 0,0036 ± 0,0017 | 0,014 ± 0,014  | %49                   | %32                       |
| İzotonik yeniden kalibrasyon  | 1.000         | 0,99 ± 0,27 | 0,97 ± 0,07 | 0,0025 ± 0,0011 | 0,010 ± 0,012  | %35                   | %23                       |
| İzotonik yeniden kalibrasyon  | 5.000         | 1,04 ± 0,06 | 0,96 ± 0,06 | 0,0013 ± 0,0003 | 0,012 ± 0,012  | %51                   | %34                       |

### Alt gruplar

![](figures/readme/tr/subgroups.png)

**İç test**

| özellik          | grup          | hasta   | sepsis   | medyan kalış (sa)   | utility [%95 GA]     | AUROC ilk 48 sa [%95 GA]   | zamanında yakalanan   | yanlış alarm alan hasta   | E/O (ilk 48 sa)   |
|:-----------------|:--------------|:--------|:---------|:--------------------|:---------------------|:---------------------------|:----------------------|:--------------------------|:------------------|
| Yaş              | < 45          | 926     | %7,2     | 37                  | 0,428 [0,336, 0,506] | 0,800 [0,751, 0,848]       | %85                   | %31                       | 0,85              |
| Yaş              | 45–64         | 2.238   | %6,8     | 38                  | 0,454 [0,389, 0,514] | 0,843 [0,815, 0,867]       | %84                   | %30                       | 1,06              |
| Yaş              | 65–79         | 2.079   | %7,8     | 39                  | 0,485 [0,426, 0,539] | 0,804 [0,766, 0,840]       | %81                   | %30                       | 1,02              |
| Yaş              | 80 +          | 808     | %7,2     | 40                  | 0,371 [0,257, 0,472] | 0,791 [0,719, 0,853]       | %78                   | %31                       | 0,85              |
| Cinsiyet         | Kadın         | 2.605   | %6,2     | 39                  | 0,427 [0,364, 0,485] | 0,804 [0,765, 0,839]       | %83                   | %31                       | 1,15              |
| Cinsiyet         | Erkek         | 3.446   | %8,1     | 38                  | 0,464 [0,415, 0,512] | 0,820 [0,795, 0,840]       | %82                   | %30                       | 0,89              |
| Yoğun bakım tipi | Dahili YBÜ    | 1.877   | %8,4     | 38                  | 0,450 [0,386, 0,507] | 0,800 [0,762, 0,831]       | %84                   | %38                       | 0,89              |
| Yoğun bakım tipi | Cerrahi YBÜ   | 1.897   | %4,7     | 38                  | 0,391 [0,295, 0,466] | 0,814 [0,765, 0,851]       | %75                   | %21                       | 1,22              |
| Yoğun bakım tipi | Kayıtlı değil | 2.277   | %8,5     | 38                  | 0,479 [0,420, 0,534] | 0,814 [0,787, 0,844]       | %84                   | %32                       | 0,96              |
| Hastane          | A             | 3.051   | %8,8     | 39                  | 0,446 [0,399, 0,492] | 0,773 [0,740, 0,800]       | %82                   | %37                       | 0,97              |
| Hastane          | B             | 3.000   | %5,7     | 38                  | 0,458 [0,399, 0,512] | 0,855 [0,824, 0,882]       | %82                   | %24                       | 0,99              |

**A → B**

| özellik          | grup          | hasta   | sepsis   | medyan kalış (sa)   | utility [%95 GA]     | AUROC ilk 48 sa [%95 GA]   | zamanında yakalanan   | yanlış alarm alan hasta   | E/O (ilk 48 sa)   |
|:-----------------|:--------------|:--------|:---------|:--------------------|:---------------------|:---------------------------|:----------------------|:--------------------------|:------------------|
| Yaş              | < 45          | 3.387   | %5,9     | 37                  | 0,254 [0,195, 0,315] | 0,648 [0,599, 0,691]       | %67                   | %32                       | 0,68              |
| Yaş              | 45–64         | 7.709   | %5,5     | 38                  | 0,252 [0,205, 0,295] | 0,690 [0,663, 0,716]       | %67                   | %35                       | 0,72              |
| Yaş              | 65–79         | 6.582   | %5,9     | 39                  | 0,282 [0,237, 0,326] | 0,679 [0,646, 0,718]       | %71                   | %39                       | 0,79              |
| Yaş              | 80 +          | 2.322   | %5,6     | 39                  | 0,250 [0,174, 0,320] | 0,723 [0,684, 0,758]       | %71                   | %35                       | 0,63              |
| Cinsiyet         | Kadın         | 9.268   | %5,3     | 38                  | 0,272 [0,233, 0,311] | 0,688 [0,665, 0,713]       | %70                   | %34                       | 0,76              |
| Cinsiyet         | Erkek         | 10.732  | %6,0     | 39                  | 0,255 [0,217, 0,288] | 0,678 [0,655, 0,702]       | %68                   | %37                       | 0,69              |
| Yoğun bakım tipi | Dahili YBÜ    | 6.923   | %5,6     | 38                  | 0,178 [0,130, 0,225] | 0,688 [0,663, 0,714]       | %71                   | %46                       | 0,80              |
| Yoğun bakım tipi | Cerrahi YBÜ   | 6.982   | %6,1     | 39                  | 0,299 [0,253, 0,339] | 0,676 [0,648, 0,707]       | %71                   | %39                       | 0,75              |
| Yoğun bakım tipi | Kayıtlı değil | 6.095   | %5,3     | 38                  | 0,312 [0,268, 0,358] | 0,675 [0,636, 0,711]       | %64                   | %20                       | 0,56              |

**En iyi ve en kötü grup arasındaki fark**

| test    | özellik          | ölçü              | en iyi − en kötü            | fark [%95 GA]         | sonuç            |
|:--------|:-----------------|:------------------|:----------------------------|:----------------------|:-----------------|
| İç test | Yaş              | utility           | 65–79 − 80 +                | 0,114 [−0,002, 0,230] | ayırt edilemiyor |
| İç test | Yaş              | AUROC (ilk 48 sa) | 45–64 − 80 +                | 0,052 [−0,006, 0,122] | ayırt edilemiyor |
| İç test | Cinsiyet         | utility           | Erkek − Kadın               | 0,037 [−0,040, 0,114] | ayırt edilemiyor |
| İç test | Cinsiyet         | AUROC (ilk 48 sa) | Erkek − Kadın               | 0,016 [−0,030, 0,062] | ayırt edilemiyor |
| İç test | Yoğun bakım tipi | utility           | Kayıtlı değil − Cerrahi YBÜ | 0,088 [−0,010, 0,199] | ayırt edilemiyor |
| İç test | Yoğun bakım tipi | AUROC (ilk 48 sa) | Cerrahi YBÜ − Dahili YBÜ    | 0,014 [−0,042, 0,073] | ayırt edilemiyor |
| İç test | Hastane          | utility           | B − A                       | 0,012 [−0,064, 0,083] | ayırt edilemiyor |
| İç test | Hastane          | AUROC (ilk 48 sa) | B − A                       | 0,083 [0,037, 0,118]  | anlamlı          |
| A → B   | Yaş              | utility           | 65–79 − 80 +                | 0,032 [−0,053, 0,122] | ayırt edilemiyor |
| A → B   | Yaş              | AUROC (ilk 48 sa) | 80 + − < 45                 | 0,074 [0,010, 0,143]  | anlamlı          |
| A → B   | Cinsiyet         | utility           | Kadın − Erkek               | 0,017 [−0,031, 0,071] | ayırt edilemiyor |
| A → B   | Cinsiyet         | AUROC (ilk 48 sa) | Kadın − Erkek               | 0,010 [−0,024, 0,046] | ayırt edilemiyor |
| A → B   | Yoğun bakım tipi | utility           | Kayıtlı değil − Dahili YBÜ  | 0,134 [0,069, 0,199]  | anlamlı          |
| A → B   | Yoğun bakım tipi | AUROC (ilk 48 sa) | Dahili YBÜ − Kayıtlı değil  | 0,013 [−0,024, 0,060] | ayırt edilemiyor |
## Bulgular

1. **Kendi hasta karışımında model iyi kalibre.** İç testte, ilk 48 saatte E/O 0,98 [0,88, 1,12], eğim 1,05 [0,98, 1,13]. Model "%5 risk" dediğinde o saatlerin gerçekten yaklaşık %5'inde sepsis etiketi var.
2. **Başka hastanede kalibrasyon bozuluyor.** A'da eğitilen model B'nin ilk 48 saatinde riski küçümsüyor (E/O 0,72 [0,67, 0,79]; ortalama tahmin, gerçek oranın ~%28 altında) ve tahminleri fazla uç (eğim 0,66 [0,60, 0,73]). Aynı model A'nın kendi test hastalarında da hafifçe kayık (E/O 0,83, eğim 0,83); B'de bu kayma büyüyor.
3. **Kısayol kalibrasyonu da çarpıtıyor.** Ana modelin B'deki E/O'su tam kayıtta 1,25 (riski abartıyor), ilk 48 saatte 0,72 (küçümsüyor): hangi saatlere bakıldığına göre hatanın yönü değişiyor. İleri saatlerde "hâlâ kayıtta olmak" sepsis oranını yükselttiği için, ilk 48 saatle eğitilen model (o saatleri hiç görmedi) tam kayıtta riski belirgin şekilde küçümsüyor (E/O 0,55–0,73). Tam kayıt üzerinden yapılan bir kalibrasyon değerlendirmesi bu yüzden yanıltıcı olurdu.
4. **Yerel veriyle kalibrasyon düzelir, alarmlar düzelmez.** Platt yöntemi B'den 5.000 hastayla kalibrasyonu neredeyse mükemmel hâle getiriyor (E/O 1,04 ± 0,06, eğim 1,02). 250 hastayla ise sonuç şansa bağlı (E/O'nun tekrarlar arası std'si 0,40). Ama A'nın olasılık eşiği kalibre edilmiş tahminlere uygulandığında utility değişmiyor: uyarlama olmadan 0,023, Platt ile 0,021 ± 0,002, eşiği yeniden seçince 0,022 ± 0,001, izotonik ile 0,012 ± 0,012. Yani **eşiğin hastaneler arasında taşınmamasının sebebi kalibrasyon değil**: model B'de hastaları yeterince iyi sıralayamıyor (AUROC 0,701). Bu, 11. aşamanın "sadece eşiği değiştirmek yetmez, ince ayar gerekir" bulgusunu başka bir yoldan doğruluyor.
5. **İç testte alt gruplar arasında anlamlı utility farkı yok.** En düşük grup 80 yaş üstü (0,371; en iyi grupla fark 0,114 [−0,002, 0,230], sınırda). Tek anlamlı fark hastanede: AUROC B'nin hastalarında daha yüksek (0,083 [0,037, 0,118]). Bu demografik değil, hastane farkı (bkz. 2. ve 9. aşamalar).
6. **B'de dahili yoğun bakım hastaları daha kötü durumda, ama sebebi sıralama değil, alarm yükü.** Dahili YBÜ'de utility 0,178, ünitesi kayıtlı olmayan hastalarda 0,312 (fark 0,134 [0,069, 0,199], anlamlı). AUROC'lar ise neredeyse aynı (0,688 ve 0,675). Fark yanlış alarmlardan geliyor: dahili YBÜ'de sepsis olmayan hastaların %46'sı en az bir alarm alıyor, ünitesi kayıtlı olmayanlarda %20. Ünite bilgisi (Unit1/Unit2) modelin bir girdisi ve A'da hastaların neredeyse yarısında kayıtlı değil; model "ünite bilinmiyor" durumunu düşük riskle ilişkilendirmiş görünüyor (bu grupta E/O 0,56).
7. **B'de genç hastalarda ayırt etme gücü daha düşük.** 45 yaş altında AUROC 0,648, 80 üstünde 0,723 (fark 0,074 [0,010, 0,143]). Aralık sıfıra yakın ve toplam 14 fark test edildi; %5 düzeyinde ~0,7 tanesinin tesadüfen "anlamlı" çıkması beklenir. Bu yüzden bu bulgu zayıf; hastane ve ünite farkları ise sıfırdan belirgin uzak.

## Ne anlama geliyor?

- **Risk yüzdesi kendi hastanesinde güvenilir, yeni hastanede değil.** Panelde gösterilen risk sayısı yeni bir hastanede kullanılacaksa, en az ~1.000 (tercihen ~5.000) yerel hastayla yeniden kalibre edilmeli. Bu ucuz bir adım: model yeniden eğitilmiyor, sadece iki sayı uyduruluyor.
- **Kalibrasyon alarm sorununu çözmüyor.** Yeni hastanede iyi alarm için 11. aşamadaki gibi ince ayar gerekiyor. Kalibrasyon ve ince ayar farklı soruları cevaplıyor: biri "sayı doğru mu?", diğeri "doğru hastaları mı yakalıyoruz?".
- **Cinsiyet ve yaş açısından belirgin bir haksızlık görülmedi**; ama alarm yükü yoğun bakım tipine göre ciddi şekilde değişiyor. Gerçek kullanımda eşik ünite bazında izlenmeli, ve eksik ünite bilgisi gibi "kayıt alışkanlığı" sinyallerinin modelden çıkarılması düşünülmeli.

**Sınırlılıklar:**

- Veri setinde etnik köken, sigorta ya da sosyoekonomik bilgi yok; adalet analizi yaş, cinsiyet ve yoğun bakım tipiyle sınırlı. Cinsiyet veri setinde ikili kodlanmış.
- Kalibrasyon saatlik sepsis etiketine göre ölçüldü; etiket, yarışma tanımı gereği sepsisten 6 saat önce başlıyor. Yani "%5 risk", "önümüzdeki ~6 saat içinde sepsis başlama olasılığı"na yakın bir anlam taşıyor.
- Alt gruplarda E/O için güven aralığı hesaplanmadı (nokta tahmini); küçük gruplarda (ör. iç testte 80 yaş üstü, 58 sepsis hastası) oynak olabilir.
- Çoklu karşılaştırma için düzeltme yapılmadı; sınırda bulgular (madde 5 ve 7) dikkatle okunmalı.
