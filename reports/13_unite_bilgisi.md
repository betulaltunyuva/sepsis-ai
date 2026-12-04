# 13. Ünite Bilgisi Olmadan Eğitim

## Soru

12. aşamada, A'da eğitilen model B hastanesinde dahili yoğun bakım (Unit1) hastalarında belirgin şekilde daha kötüydü: AUROC aynıyken çok daha fazla yanlış alarm veriyordu. Ünite alanları modelin girdisi ve A hastanesindeki hastaların ~%47'sinde hiç kayıtlı değil; model "ünite kayıtlı değil" bilgisini düşük risk gibi öğrenmiş görünüyordu. Bu aşamanın sorusu: **Ünite bilgisi modelden çıkarılırsa ünite grupları arasındaki fark kapanır mı, ve bunun genel başarıya bedeli ne?**

## Yöntem

- İki LightGBM: mevcut model (194 özellik) ve aynı ayarlarla, Unit1 ve Unit2 olmadan eğitilen model (192 özellik).
- Her biri 3 tohumla (42, 7, 123), iki düzende: iç test ve A'da eğit → A test ve B. Eşikler doğrulama setinde (tam kayıt ve ilk 48 saat için ayrı ayrı) seçildi.
- Tohum 42 modelleri hasta bazlı eşleştirilmiş bootstrap (1000 çekiliş) ile karşılaştırıldı; ünite grupları arasındaki farkın güven aralığı bağımsız bootstrap'lerin farkıyla hesaplandı.

## Sonuçlar

![](figures/readme/tr/no_unit.png)

### Genel başarı (3 tohumun ortalaması ± std)

| test    | model                          | utility (tam kayıt)   | utility (ilk 48 sa)   | AUROC (tam kayıt)   | AUROC (ilk 48 sa)   |
|:--------|:-------------------------------|:----------------------|:----------------------|:--------------------|:--------------------|
| İç test | Ünite bilgisiyle (194 özellik) | 0,440 ± 0,010         | 0,220 ± 0,012         | 0,850 ± 0,002       | 0,812 ± 0,003       |
| İç test | Ünite bilgisi olmadan (192)    | 0,439 ± 0,002         | 0,214 ± 0,003         | 0,847 ± 0,003       | 0,807 ± 0,005       |
| A → A   | Ünite bilgisiyle (194 özellik) | 0,425 ± 0,005         | 0,172 ± 0,009         | 0,820 ± 0,002       | 0,770 ± 0,003       |
| A → A   | Ünite bilgisi olmadan (192)    | 0,420 ± 0,009         | 0,165 ± 0,012         | 0,818 ± 0,003       | 0,765 ± 0,004       |
| A → B   | Ünite bilgisiyle (194 özellik) | 0,268 ± 0,013         | 0,027 ± 0,024         | 0,768 ± 0,009       | 0,693 ± 0,013       |
| A → B   | Ünite bilgisi olmadan (192)    | 0,255 ± 0,023         | 0,020 ± 0,012         | 0,759 ± 0,011       | 0,680 ± 0,016       |

### Tohum 42: güven aralıkları ve eşleştirilmiş fark (tam kayıt)

| test    | ünite bilgisiyle     | ünite bilgisi olmadan   | fark (olmadan − ile)    | sonuç                     |
|:--------|:---------------------|:------------------------|:------------------------|:--------------------------|
| İç test | 0,451 [0,414, 0,489] | 0,438 [0,399, 0,475]    | −0,013 [−0,026, −0,000] | anlamlı şekilde daha kötü |
| A → A   | 0,422 [0,374, 0,468] | 0,427 [0,381, 0,474]    | +0,005 [−0,016, 0,026]  | ayırt edilemiyor          |
| A → B   | 0,262 [0,237, 0,290] | 0,265 [0,241, 0,292]    | +0,003 [−0,006, 0,012]  | ayırt edilemiyor          |

### Ünite gruplarında (3 tohumun ortalaması, tam kayıt)

**A → B**

| ünite               | model                          | utility   | yanlış alarm alan hasta   | zamanında yakalanan   | AUROC (ilk 48 sa)   | E/O (ilk 48 sa)   |
|:--------------------|:-------------------------------|:----------|:--------------------------|:----------------------|:--------------------|:------------------|
| Dahili YBÜ          | Ünite bilgisiyle (194 özellik) | 0,193     | %42                       | %69                   | 0,705               | 0,82              |
| Dahili YBÜ          | Ünite bilgisi olmadan (192)    | 0,202     | %32                       | %62                   | 0,701               | 0,66              |
| Cerrahi YBÜ         | Ünite bilgisiyle (194 özellik) | 0,302     | %36                       | %70                   | 0,677               | 0,82              |
| Cerrahi YBÜ         | Ünite bilgisi olmadan (192)    | 0,271     | %48                       | %72                   | 0,668               | 0,89              |
| Ünite kayıtlı değil | Ünite bilgisiyle (194 özellik) | 0,308     | %18                       | %61                   | 0,686               | 0,58              |
| Ünite kayıtlı değil | Ünite bilgisi olmadan (192)    | 0,294     | %21                       | %59                   | 0,664               | 0,58              |

**İç test**

| ünite               | model                          | utility   | yanlış alarm alan hasta   | zamanında yakalanan   | AUROC (ilk 48 sa)   | E/O (ilk 48 sa)   |
|:--------------------|:-------------------------------|:----------|:--------------------------|:----------------------|:--------------------|:------------------|
| Dahili YBÜ          | Ünite bilgisiyle (194 özellik) | 0,432     | %38                       | %83                   | 0,800               | 0,89              |
| Dahili YBÜ          | Ünite bilgisi olmadan (192)    | 0,436     | %36                       | %82                   | 0,800               | 0,85              |
| Cerrahi YBÜ         | Ünite bilgisiyle (194 özellik) | 0,380     | %21                       | %75                   | 0,803               | 1,31              |
| Cerrahi YBÜ         | Ünite bilgisi olmadan (192)    | 0,395     | %27                       | %82                   | 0,797               | 1,49              |
| Ünite kayıtlı değil | Ünite bilgisiyle (194 özellik) | 0,473     | %32                       | %85                   | 0,811               | 0,99              |
| Ünite kayıtlı değil | Ünite bilgisi olmadan (192)    | 0,461     | %33                       | %85                   | 0,806               | 0,98              |

### Ünite gruplarında güven aralıkları (tohum 42, tam kayıt)

**A → B**

| ünite               | ünite bilgisiyle     | ünite bilgisi olmadan   | fark (olmadan − ile)    | sonuç                     |
|:--------------------|:---------------------|:------------------------|:------------------------|:--------------------------|
| Dahili YBÜ          | 0,178 [0,130, 0,225] | 0,215 [0,173, 0,259]    | +0,037 [0,018, 0,057]   | anlamlı şekilde daha iyi  |
| Cerrahi YBÜ         | 0,299 [0,253, 0,339] | 0,280 [0,235, 0,323]    | −0,019 [−0,033, −0,005] | anlamlı şekilde daha kötü |
| Ünite kayıtlı değil | 0,312 [0,268, 0,358] | 0,304 [0,262, 0,350]    | −0,008 [−0,020, 0,004]  | ayırt edilemiyor          |

**İç test**

| ünite               | ünite bilgisiyle     | ünite bilgisi olmadan   | fark (olmadan − ile)   | sonuç            |
|:--------------------|:---------------------|:------------------------|:-----------------------|:-----------------|
| Dahili YBÜ          | 0,450 [0,386, 0,507] | 0,433 [0,368, 0,490]    | −0,017 [−0,039, 0,005] | ayırt edilemiyor |
| Cerrahi YBÜ         | 0,391 [0,295, 0,466] | 0,389 [0,291, 0,469]    | −0,001 [−0,030, 0,030] | ayırt edilemiyor |
| Ünite kayıtlı değil | 0,479 [0,420, 0,534] | 0,464 [0,407, 0,516]    | −0,015 [−0,036, 0,005] | ayırt edilemiyor |

### En iyi ve en kötü ünite arasındaki fark (tohum 42)

| test    | model                          | en iyi − en kötü ünite            | fark [%95 GA]         | sonuç            |
|:--------|:-------------------------------|:----------------------------------|:----------------------|:-----------------|
| İç test | Ünite bilgisiyle (194 özellik) | Ünite kayıtlı değil − Cerrahi YBÜ | 0,088 [−0,010, 0,199] | ayırt edilemiyor |
| İç test | Ünite bilgisi olmadan (192)    | Ünite kayıtlı değil − Cerrahi YBÜ | 0,074 [−0,025, 0,183] | ayırt edilemiyor |
| A → A   | Ünite bilgisiyle (194 özellik) | Ünite kayıtlı değil − Cerrahi YBÜ | 0,207 [0,018, 0,434]  | anlamlı          |
| A → A   | Ünite bilgisi olmadan (192)    | Dahili YBÜ − Cerrahi YBÜ          | 0,225 [0,037, 0,466]  | anlamlı          |
| A → B   | Ünite bilgisiyle (194 özellik) | Ünite kayıtlı değil − Dahili YBÜ  | 0,134 [0,069, 0,199]  | anlamlı          |
| A → B   | Ünite bilgisi olmadan (192)    | Ünite kayıtlı değil − Dahili YBÜ  | 0,089 [0,024, 0,152]  | anlamlı          |
## Bulgular

1. **Ünite bilgisinin genel başarıya katkısı çok küçük.** 3 tohumun ortalamasında iç testte 0,440 → 0,439, A → B'de 0,268 ± 0,013 → 0,255 ± 0,023; farklar tohumlar arası oynamanın içinde. Tohum 42'de eşleştirilmiş fark iç testte −0,013 [−0,026, −0,000] (sınırda), B'de +0,003 [−0,006, 0,012] (ayırt edilemiyor).
2. **Tohum 42'de dahili YBÜ belirgin şekilde iyileşiyor, ama bu tutarlı değil.** Tohum 42'de B'nin dahili YBÜ hastalarında utility +0,037 [0,018, 0,057] artıyor (anlamlı). Üç tohumda ise sonuç 0,178 → 0,174, 0,178 → 0,215, 0,224 → 0,216; sadece 1 tohumda iyileşme var. Tek tohumlu bir bootstrap'in yanıltabileceği, 10. aşamadaki dersin aynısı.
3. **Alarmlar üniteler arasında yer değiştiriyor.** Ünite bilgisi olmadan, B'de dahili YBÜ'de yanlış alarm alan hasta oranı %42 → %32 düşüyor, cerrahi YBÜ'de ise %36 → %48 artıyor (3 tohum ortalaması). Tohum 42'de cerrahi YBÜ'nün utility'si −0,019 [−0,033, −0,005] düşüyor. Model hastaları ünite içinde aynı iyilikte sıralıyor (dahili YBÜ'de AUROC 0,705 ve 0,701); değişen, tek bir eşiğin hangi ünitede ne kadar alarm ürettiği.
4. **Ünite farkı biraz daralıyor ama kapanmıyor.** B'de ünitesi kayıtlı olmayanlar ile dahili YBÜ arasındaki utility farkı 3 tohumda ortalama 0,115 ± 0,023 → 0,093 ± 0,013. Tohum 42'de fark 0,134 [0,069, 0,199] → 0,089 [0,024, 0,152]; hâlâ anlamlı.

## Ne anlama geliyor?

- **12. aşamadaki tahmin kısmen doğru, ama asıl sebep değil.** Ünite bilgisi alarmların hangi üniteye düştüğünü etkiliyor, fakat dahili YBÜ'nün B'deki düşük skoru onsuz da büyük ölçüde sürüyor. Fark muhtemelen ünitelerin hasta karışımından ve tüm hastalara tek bir eşik uygulanmasından geliyor.
- **Özelliği çıkarmak ucuz ama çözüm değil.** Genel başarıya bedeli neredeyse yok; kayıt alışkanlığına dayanan bir sinyali kaldırdığı için modeli daha savunulabilir kılıyor. Ama ünite farkını kapatmıyor, alarm yükünü cerrahi YBÜ'ye kaydırıyor.
- **Daha umut verici yol: ünite bazında eşik ya da kalibrasyon.** Aynı AUROC'la farklı alarm yükü, her ünite için ayrı eşik (ya da 12. aşamadaki gibi ünite bazında yeniden kalibrasyon) seçilerek dengelenebilir. Bu, yeni hastanede ünite başına yerel veri gerektirir.
- **Yöntem dersi tekrarlandı:** Tohum 42'deki "anlamlı" iyileşme üç tohumda tutarlı çıkmadı. Alt grup sonuçları da tek tohumla değil, birden çok tohumla raporlanmalı.

**Sınırlılıklar:** Sadece LightGBM ve sadece ünite alanları denendi; ölçüm sayıları gibi diğer kayıt alışkanlığı sinyalleri (10. aşamadaki "zaman bilgisi yok" modeli bunların bir kısmını çıkarıyordu) ayrıca incelenmedi. Ünite bilgisi B'de hastaların ~%30'unda kayıtlı değil; bu hastaların gerçekte hangi ünitede yattığı bilinmiyor.
