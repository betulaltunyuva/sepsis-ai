# 11. Hastaneye Uyarlama

## Soru

10. aşama, kısayolu kaldırmanın başka hastaneye taşınmayı düzeltmediğini gösterdi: A'da eğitilen modeller B hastanesinin ilk 48 saatinde klinik kural (SIRS) seviyesinde kaldı. Bu aşamanın sorusu: **B'den az miktarda veri toplanırsa model ne kadar iyileşir, ve kaç hasta yeterli olur?**

## Yöntem

- B'nin 20.000 hastası, sepsis oranı korunarak ikiye ayrıldı: **uyarlama havuzu** (10.000) ve **B test seti** (10.000 hasta, ilk 48 saatte 368 sepsis hastası). Test setine hiçbir uyarlama adımında dokunulmadı (`splits/hospital_b_adaptation.csv`).
- Havuzdan 250, 500, 1.000, 2.500, 5.000, 10.000 hastalık örnekler çekildi; her büyüklük 5 kez farklı hastalarla tekrarlandı.
- Başlangıç modeli: 10. aşamanın "ilk 48 sa ile eğitim" LightGBM'i (A'da eğitildi).
- Tüm eğitim, eşik seçimi ve değerlendirme her hastanın ilk 48 saatinde yapıldı.

| Strateji | Ne yapılıyor |
|---|---|
| Uyarlama yok | A modeli, A'nın doğrulama setinde seçilen eşikle (bugünkü durum) |
| Sadece eşik | Aynı A modeli; eşik B örneğinin tamamında yeniden seçiliyor. Model değişmiyor |
| İnce ayar | A modeline, B örneğinin %70'iyle 100 yeni ağaç ekleniyor (öğrenme oranı 0,02); eşik kalan %30'da |
| Sadece B modeli | A unutulur; B örneğinin %70'iyle sıfırdan model; eşik kalan %30'da |
| SIRS | Klinik kural; eşik B örneğinin tamamında seçiliyor |

Örneklerdeki sepsis hastası sayısı (küçük örneklerde çok az olduğuna dikkat):

| B'den kullanılan hasta   | örnekteki sepsis hastası (ortalama, en az–en çok)   |
|:-------------------------|:----------------------------------------------------|
| 250                      | 10 (6–15)                                           |
| 500                      | 19 (16–22)                                          |
| 1.000                    | 37 (21–48)                                          |
| 2.500                    | 94 (87–102)                                         |
| 5.000                    | 190 (183–206)                                       |
| 10.000                   | 375 (375–375)                                       |

## Sonuçlar

![](figures/uyarlama.png)

### Utility (5 tekrarın ortalaması ± std)

|                                 | 250            | 500            | 1.000         | 2.500         | 5.000         | 10.000        |
|:--------------------------------|:---------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| Uyarlama yok (A eşiği)          | 0,023 ± 0,000  | 0,023 ± 0,000  | 0,023 ± 0,000 | 0,023 ± 0,000 | 0,023 ± 0,000 | 0,023 ± 0,000 |
| Sadece eşik (B'de seçildi)      | 0,011 ± 0,015  | 0,020 ± 0,005  | 0,014 ± 0,009 | 0,018 ± 0,011 | 0,022 ± 0,001 | 0,021 ± 0,000 |
| İnce ayar (A modeli + B verisi) | 0,025 ± 0,062  | 0,021 ± 0,060  | 0,075 ± 0,041 | 0,068 ± 0,047 | 0,134 ± 0,007 | 0,173 ± 0,020 |
| Sadece B modeli                 | −0,017 ± 0,045 | −0,047 ± 0,134 | 0,019 ± 0,053 | 0,053 ± 0,029 | 0,112 ± 0,018 | 0,139 ± 0,021 |
| SIRS (eşik B'de seçildi)        | 0,008 ± 0,009  | 0,011 ± 0,008  | 0,008 ± 0,009 | 0,011 ± 0,008 | 0,015 ± 0,000 | 0,015 ± 0,000 |

### AUROC (5 tekrarın ortalaması ± std)

|                                 | 250           | 500           | 1.000         | 2.500         | 5.000         | 10.000        |
|:--------------------------------|:--------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| Uyarlama yok (A eşiği)          | 0,709 ± 0,000 | 0,709 ± 0,000 | 0,709 ± 0,000 | 0,709 ± 0,000 | 0,709 ± 0,000 | 0,709 ± 0,000 |
| Sadece eşik (B'de seçildi)      | 0,709 ± 0,000 | 0,709 ± 0,000 | 0,709 ± 0,000 | 0,709 ± 0,000 | 0,709 ± 0,000 | 0,709 ± 0,000 |
| İnce ayar (A modeli + B verisi) | 0,742 ± 0,008 | 0,741 ± 0,030 | 0,776 ± 0,017 | 0,793 ± 0,006 | 0,800 ± 0,002 | 0,816 ± 0,005 |
| Sadece B modeli                 | 0,673 ± 0,015 | 0,691 ± 0,037 | 0,733 ± 0,029 | 0,771 ± 0,009 | 0,790 ± 0,006 | 0,804 ± 0,005 |
| SIRS (eşik B'de seçildi)        | 0,651 ± 0,000 | 0,651 ± 0,000 | 0,651 ± 0,000 | 0,651 ± 0,000 | 0,651 ± 0,000 | 0,651 ± 0,000 |

### 1.000 hasta ile: güven aralıkları ve karşılaştırmalar (ilk tekrar)

|                                 | utility [%95 GA]      |
|:--------------------------------|:----------------------|
| Uyarlama yok (A eşiği)          | 0,023 [−0,006, 0,051] |
| Sadece eşik (B'de seçildi)      | 0,004 [−0,001, 0,011] |
| İnce ayar (A modeli + B verisi) | 0,016 [0,005, 0,029]  |
| Sadece B modeli                 | 0,008 [−0,004, 0,022] |
| SIRS (eşik B'de seçildi)        | 0,015 [0,003, 0,028]  |

| karşılaştırma                                                | fark [%95 GA]           | sonuç                     |
|:-------------------------------------------------------------|:------------------------|:--------------------------|
| Sadece eşik (B'de seçildi) − Uyarlama yok (A eşiği)          | −0,018 [−0,046, 0,009]  | ayırt edilemiyor          |
| İnce ayar (A modeli + B verisi) − Uyarlama yok (A eşiği)     | −0,006 [−0,032, 0,021]  | ayırt edilemiyor          |
| Sadece B modeli − Uyarlama yok (A eşiği)                     | −0,015 [−0,043, 0,015]  | ayırt edilemiyor          |
| İnce ayar (A modeli + B verisi) − Sadece eşik (B'de seçildi) | +0,012 [0,003, 0,023]   | anlamlı şekilde daha iyi  |
| Sadece B modeli − İnce ayar (A modeli + B verisi)            | −0,008 [−0,017, −0,000] | anlamlı şekilde daha kötü |
| İnce ayar (A modeli + B verisi) − SIRS (eşik B'de seçildi)   | +0,001 [−0,014, 0,016]  | ayırt edilemiyor          |
| Sadece eşik (B'de seçildi) − SIRS (eşik B'de seçildi)        | −0,011 [−0,024, 0,002]  | ayırt edilemiyor          |

### 10.000 hasta ile: güven aralıkları ve karşılaştırmalar (ilk tekrar)

|                                 | utility [%95 GA]      |
|:--------------------------------|:----------------------|
| Uyarlama yok (A eşiği)          | 0,023 [−0,006, 0,051] |
| Sadece eşik (B'de seçildi)      | 0,021 [−0,010, 0,051] |
| İnce ayar (A modeli + B verisi) | 0,155 [0,103, 0,202]  |
| Sadece B modeli                 | 0,107 [0,058, 0,160]  |
| SIRS (eşik B'de seçildi)        | 0,015 [0,003, 0,028]  |

| karşılaştırma                                                | fark [%95 GA]           | sonuç                     |
|:-------------------------------------------------------------|:------------------------|:--------------------------|
| Sadece eşik (B'de seçildi) − Uyarlama yok (A eşiği)          | −0,002 [−0,004, 0,002]  | ayırt edilemiyor          |
| İnce ayar (A modeli + B verisi) − Uyarlama yok (A eşiği)     | +0,132 [0,094, 0,169]   | anlamlı şekilde daha iyi  |
| Sadece B modeli − Uyarlama yok (A eşiği)                     | +0,085 [0,040, 0,129]   | anlamlı şekilde daha iyi  |
| İnce ayar (A modeli + B verisi) − Sadece eşik (B'de seçildi) | +0,134 [0,096, 0,170]   | anlamlı şekilde daha iyi  |
| Sadece B modeli − İnce ayar (A modeli + B verisi)            | −0,047 [−0,077, −0,015] | anlamlı şekilde daha kötü |
| İnce ayar (A modeli + B verisi) − SIRS (eşik B'de seçildi)   | +0,140 [0,091, 0,185]   | anlamlı şekilde daha iyi  |
| Sadece eşik (B'de seçildi) − SIRS (eşik B'de seçildi)        | +0,006 [−0,024, 0,036]  | ayırt edilemiyor          |

## Bulgular

1. **Sadece eşiği değiştirmek işe yaramıyor.** Ne kadar veri olursa olsun B'de seçilen eşik 0,011–0,022 arasında kalıyor; uyarlama yapmadan 0,023. Sorun eşikte değil, modelin hastaları sıralamasında: A modelinin AUROC'u B'de 0,709.
2. **İnce ayar yeterli veriyle güçlü ve güvenilir.** 5.000 hastadan itibaren tekrarlar arasında tutarlı: 0,134 ± 0,007. 10.000 hastayla 0,173 ± 0,020; ilk tekrarda uyarlama yapmamaya göre fark +0,132 [0,094, 0,169] (anlamlı şekilde daha iyi). Bu, aynı modelin kendi hastanesinde (A → A) aldığı skoru (0,149) geçiyor.
3. **Küçük örneklerde sonuç şansa bağlı.** 250–2.500 hastada ince ayarın standart sapması 0,041–0,062; bazı tekrarlarda uyarlamasız modelin bile altına düşüyor. Örnekte çok az sepsis hastası olduğu için (bkz. tablo) eşik güvenilir seçilemiyor.
4. **Model küçük veriyle de iyileşiyor; zor olan eşik seçimi.** İnce ayarın AUROC'u 250 hastayla bile 0,709 → 0,742 artıyor ve veri arttıkça düzenli olarak yükselerek 10.000 hastada 0,816 oluyor. Utility'deki büyük dalgalanmanın muhtemel sebebi, az sayıda sepsis hastasıyla seçilen eşik (eşik, örneğin %30'unda seçiliyor).
5. **A'nın bilgisi işe yarıyor.** İnce ayar, sıfırdan eğitilen B modelini her büyüklükte geçiyor; 10.000 hastada 0,173 ve 0,139 (Sadece B − İnce ayar = −0,047 [−0,077, −0,015], anlamlı şekilde daha kötü). Küçük örneklerde sıfırdan model, uyarlamasız A modelinden bile kötü.
6. **Klinik kural uyarlanınca da değişmiyor.** SIRS'in eşiği B'de seçildiğinde bile utility 0,008–0,015.

## Ne anlama geliyor?

Yeni bir hastanede bu model **olduğu gibi kullanılamaz**: klinik kural seviyesinde kalır ve sadece alarm eşiğini ayarlamak bunu düzeltmez. Ama **A modeli, yeni hastanenin verisiyle ince ayarlanınca** başarı belirgin şekilde artıyor ve 10.000 hastayla kendi hastanesindeki seviyeyi geçiyor. Pratik çıkarım: güvenilir bir uyarlama için yeni hastaneden yaklaşık **5.000 yoğun bakım hastası** (bu veri setinde ~190 sepsis hastası) gerekiyor; daha azında sonuç şansa bağlı.

**Sınırlılıklar ve sonraki adımlar:**

- İnce ayar ayarları (100 ağaç, öğrenme oranı 0,02) sabit tutuldu; küçük örnekler için daha temkinli ayarlar ya da eşiği daha fazla hastayla seçmek (ör. çapraz doğrulama) küçük örneklerdeki dalgalanmayı azaltabilir.
- Sadece bir yeni hastane (B) test edildi; bulgunun başka hastanelerde de geçerli olup olmadığı bilinmiyor.
- Gerçek kullanımda uyarlama verisi zaman içinde birikir; sürekli güncellenen bir model ayrıca incelenmeli.
