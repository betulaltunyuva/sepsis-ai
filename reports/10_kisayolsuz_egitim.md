# 10. Kısayola Dayanamayan Eğitim

## Soru

9. aşama, kayıt uzunluğu kısayolunun skorları şişirdiğini ve kısayolun işlemediği ilk 48 saatte zaman bilgisi olmayan modelin B hastanesine daha iyi taşındığını gösterdi. Bu aşamada şu soruyu soruyoruz: **Kısayolu öğrenemeyecek şekilde eğitilen bir model, gerçekçi koşullarda ve başka bir hastanede daha iyi mi?**

## Yöntem

Dört LightGBM sürümü, her biri 3 tohumla (42, 7, 123) ve iki düzende (iç test; A'da eğit → A ve B'de test):

| Sürüm | Özellikler | Eğitim verisi |
|---|---|---|
| Tam kayıt, tüm özellikler (mevcut) | 194 | Tam kayıtlar |
| Tam kayıt, zaman bilgisi yok | 168 (ICULOS ve ölçüm sayıları yok) | Tam kayıtlar |
| İlk 48 sa ile eğitim | 194 | Her hastanın sadece ilk 48 saati |
| İlk 48 sa ile eğitim, zaman bilgisi yok | 168 | Her hastanın sadece ilk 48 saati |

Ufukla eğitilen modeller, kayıtta neredeyse sadece sepsis hastalarının kaldığı ileri saatleri hiç görmez; erken durdurma da doğrulama setinin ilk 48 saatinde yapılır. Değerlendirme 9. aşamayla aynı: her hastanın ilk *H* saati, eşik doğrulama setinin aynı ufkunda seçilir. 48 saatte tohum 42 modelleri hasta bazlı eşleştirilmiş bootstrap (1.000 çekiliş) ile karşılaştırıldı.

## Sonuçlar

![](figures/kisayolsuz_egitim.png)

### İlk 48 saat: 3 tohumun ortalaması ± standart sapma

|                                         | İç test       | A → A         | A → B         |
|:----------------------------------------|:--------------|:--------------|:--------------|
| Tam kayıt, tüm özellikler (mevcut)      | 0,220 ± 0,012 | 0,172 ± 0,009 | 0,027 ± 0,024 |
| Tam kayıt, zaman bilgisi yok            | 0,202 ± 0,014 | 0,149 ± 0,012 | 0,036 ± 0,016 |
| İlk 48 sa ile eğitim                    | 0,216 ± 0,016 | 0,149 ± 0,004 | 0,020 ± 0,010 |
| İlk 48 sa ile eğitim, zaman bilgisi yok | 0,201 ± 0,005 | 0,149 ± 0,015 | 0,009 ± 0,010 |

### Tam kayıt (standart değerlendirme): 3 tohumun ortalaması ± standart sapma

|                                         | İç test       | A → A         | A → B         |
|:----------------------------------------|:--------------|:--------------|:--------------|
| Tam kayıt, tüm özellikler (mevcut)      | 0,440 ± 0,010 | 0,425 ± 0,005 | 0,268 ± 0,013 |
| Tam kayıt, zaman bilgisi yok            | 0,407 ± 0,013 | 0,368 ± 0,011 | 0,227 ± 0,016 |
| İlk 48 sa ile eğitim                    | 0,375 ± 0,002 | 0,346 ± 0,008 | 0,139 ± 0,027 |
| İlk 48 sa ile eğitim, zaman bilgisi yok | 0,323 ± 0,009 | 0,269 ± 0,003 | 0,071 ± 0,017 |

### Ufka göre (3 tohumun ortalaması)

**A → B**

|                                         |   ilk 24 sa |   ilk 36 sa |   ilk 48 sa |   ilk 60 sa |   tam kayıt |
|:----------------------------------------|------------:|------------:|------------:|------------:|------------:|
| Tam kayıt, tüm özellikler (mevcut)      |       0,019 |       0,031 |       0,027 |       0,056 |       0,268 |
| Tam kayıt, zaman bilgisi yok            |       0,023 |       0,032 |       0,036 |       0,057 |       0,227 |
| İlk 48 sa ile eğitim                    |       0,023 |       0,025 |       0,020 |       0,037 |       0,139 |
| İlk 48 sa ile eğitim, zaman bilgisi yok |       0,014 |       0,012 |       0,009 |       0,020 |       0,071 |

**İç test**

|                                         |   ilk 24 sa |   ilk 36 sa |   ilk 48 sa |   ilk 60 sa |   tam kayıt |
|:----------------------------------------|------------:|------------:|------------:|------------:|------------:|
| Tam kayıt, tüm özellikler (mevcut)      |       0,233 |       0,214 |       0,220 |       0,253 |       0,440 |
| Tam kayıt, zaman bilgisi yok            |       0,235 |       0,197 |       0,202 |       0,233 |       0,407 |
| İlk 48 sa ile eğitim                    |       0,229 |       0,210 |       0,216 |       0,240 |       0,375 |
| İlk 48 sa ile eğitim, zaman bilgisi yok |       0,229 |       0,207 |       0,201 |       0,217 |       0,323 |

### İlk 48 saat: güven aralıkları (tohum 42)

|                                         | İç test               | A → A                 | A → B                 |
|:----------------------------------------|:----------------------|:----------------------|:----------------------|
| Tam kayıt, tüm özellikler (mevcut)      | 0,234 [0,174, 0,288]  | 0,165 [0,077, 0,241]  | 0,012 [−0,017, 0,042] |
| Tam kayıt, zaman bilgisi yok            | 0,212 [0,141, 0,269]  | 0,157 [0,072, 0,233]  | 0,049 [0,020, 0,076]  |
| İlk 48 sa ile eğitim                    | 0,229 [0,175, 0,279]  | 0,150 [0,080, 0,218]  | 0,032 [0,010, 0,054]  |
| İlk 48 sa ile eğitim, zaman bilgisi yok | 0,205 [0,153, 0,252]  | 0,155 [0,086, 0,222]  | 0,012 [−0,011, 0,034] |
| SIRS (klinik kural)                     | 0,008 [−0,005, 0,023] | 0,001 [−0,015, 0,019] | 0,023 [0,014, 0,035]  |

| test    | karşılaştırma                                                                | fark [%95 GA]           | sonuç                     |
|:--------|:-----------------------------------------------------------------------------|:------------------------|:--------------------------|
| İç test | İlk 48 sa ile eğitim − Tam kayıt, tüm özellikler (mevcut)                    | −0,004 [−0,032, 0,022]  | ayırt edilemiyor          |
| İç test | İlk 48 sa ile eğitim, zaman bilgisi yok − Tam kayıt, tüm özellikler (mevcut) | −0,028 [−0,058, −0,000] | anlamlı şekilde daha kötü |
| İç test | Tam kayıt, zaman bilgisi yok − Tam kayıt, tüm özellikler (mevcut)            | −0,023 [−0,054, 0,006]  | ayırt edilemiyor          |
| İç test | İlk 48 sa ile eğitim, zaman bilgisi yok − Tam kayıt, zaman bilgisi yok       | −0,006 [−0,042, 0,034]  | ayırt edilemiyor          |
| İç test | İlk 48 sa ile eğitim, zaman bilgisi yok − İlk 48 sa ile eğitim               | −0,024 [−0,047, −0,002] | anlamlı şekilde daha kötü |
| İç test | İlk 48 sa ile eğitim, zaman bilgisi yok − SIRS (klinik kural)                | +0,196 [0,145, 0,242]   | anlamlı şekilde daha iyi  |
| A → A   | İlk 48 sa ile eğitim − Tam kayıt, tüm özellikler (mevcut)                    | −0,015 [−0,053, 0,030]  | ayırt edilemiyor          |
| A → A   | İlk 48 sa ile eğitim, zaman bilgisi yok − Tam kayıt, tüm özellikler (mevcut) | −0,010 [−0,047, 0,027]  | ayırt edilemiyor          |
| A → A   | Tam kayıt, zaman bilgisi yok − Tam kayıt, tüm özellikler (mevcut)            | −0,008 [−0,048, 0,035]  | ayırt edilemiyor          |
| A → A   | İlk 48 sa ile eğitim, zaman bilgisi yok − Tam kayıt, zaman bilgisi yok       | −0,002 [−0,044, 0,044]  | ayırt edilemiyor          |
| A → A   | İlk 48 sa ile eğitim, zaman bilgisi yok − İlk 48 sa ile eğitim               | +0,004 [−0,034, 0,044]  | ayırt edilemiyor          |
| A → A   | İlk 48 sa ile eğitim, zaman bilgisi yok − SIRS (klinik kural)                | +0,153 [0,085, 0,224]   | anlamlı şekilde daha iyi  |
| A → B   | İlk 48 sa ile eğitim − Tam kayıt, tüm özellikler (mevcut)                    | +0,020 [0,003, 0,036]   | anlamlı şekilde daha iyi  |
| A → B   | İlk 48 sa ile eğitim, zaman bilgisi yok − Tam kayıt, tüm özellikler (mevcut) | +0,000 [−0,015, 0,015]  | ayırt edilemiyor          |
| A → B   | Tam kayıt, zaman bilgisi yok − Tam kayıt, tüm özellikler (mevcut)            | +0,037 [0,022, 0,053]   | anlamlı şekilde daha iyi  |
| A → B   | İlk 48 sa ile eğitim, zaman bilgisi yok − Tam kayıt, zaman bilgisi yok       | −0,037 [−0,053, −0,020] | anlamlı şekilde daha kötü |
| A → B   | İlk 48 sa ile eğitim, zaman bilgisi yok − İlk 48 sa ile eğitim               | −0,020 [−0,034, −0,005] | anlamlı şekilde daha kötü |
| A → B   | İlk 48 sa ile eğitim, zaman bilgisi yok − SIRS (klinik kural)                | −0,011 [−0,036, 0,012]  | ayırt edilemiyor          |

### Modeller zamana ne kadar yaslanıyor? (SHAP, iç test, ilk 48 saat)

|                                         | zaman özelliklerinin |SHAP| payı   | en önemli 5 özellik                                                                                                                                                                |
|:----------------------------------------|:-----------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Tam kayıt, tüm özellikler (mevcut)      | %9,1                               | FiO2 (verilen oksijen) · son ölçümden beri geçen saat, Hastane yatışından YB'ye geçen süre, Yoğun bakımdaki saat, Laktat · son ölçümden beri geçen saat, Kreatinin                 |
| Tam kayıt, zaman bilgisi yok            | %0,0                               | FiO2 (verilen oksijen) · son ölçümden beri geçen saat, Hastane yatışından YB'ye geçen süre, SIRS puanı, Laktat · son ölçümden beri geçen saat, Lökosit (WBC) · son iki ölçüm farkı |
| İlk 48 sa ile eğitim                    | %6,7                               | FiO2 (verilen oksijen) · son ölçümden beri geçen saat, Hastane yatışından YB'ye geçen süre, BUN (üre), Kreatinin, Şok indeksi (nabız/tansiyon)                                     |
| İlk 48 sa ile eğitim, zaman bilgisi yok | %0,0                               | FiO2 (verilen oksijen) · son ölçümden beri geçen saat, Hastane yatışından YB'ye geçen süre, BUN (üre), Kreatinin, Laktat · son ölçümden beri geçen saat                            |

## Bulgular

Bulgular **üç tohumun ortalamasına** dayanıyor. Tablodaki bootstrap güven aralıkları tek bir tohuma (42) ait; test hastalarının rastgeleliğini ölçer, eğitimin rastgeleliğini ölçmez (bkz. bulgu 6).

1. **Kısayolsuz eğitim B hastanesine taşınmayı düzeltmiyor.** B'nin ilk 48 saatinde dört sürümün tohum ortalamaları 0,009–0,036; SIRS 0,023. En yüksek ortalama: Tam kayıt, zaman bilgisi yok (0,036), ama farklar tohumlar arası oynamayla aynı büyüklükte (std 0,010–0,024).
2. **B'deki tek tohumlu farklar tutarlı değil.** Tohum 42'de İlk 48 sa ile eğitim − mevcut model = +0,020 [0,003, 0,036] (anlamlı şekilde daha iyi), ama üç tohumun ortalamasında sıralama tersine dönüyor (0,020 ve 0,027). Bu yüzden B'de sürümler arasında bir kazanan ilan edilemez.
3. **Aynı hastanede ufukla eğitmenin bedeli küçük.** İlk 48 saatte tohum ortalamaları: iç testte mevcut model 0,220, İlk 48 sa ile eğitim 0,216 (fark yok denecek kadar az); A → A'da 0,172 ve 0,149 (~0,02 puan düşük; A → A'da eğitim verisi yarı yarıya). Zaman bilgisi de çıkarılınca iç testte 0,201 (tohum 42'de fark −0,028 [−0,058, −0,000]).
4. **Ufukla eğitilen model zamana daha az yaslanıyor.** SHAP'te zaman özelliklerinin payı %9,1 → %6,7; "Yoğun bakımdaki saat" en önemli beş özellikten çıkıyor, yerine BUN, kreatinin ve şok indeksi giriyor.
5. **Standart değerlendirmede bedel:** tam kayıtta mevcut model iç testte 0,440, ufukla eğitilen zaman bilgisiz model 0,323. Kısayolu kullanmayan model, kısayolun ödüllendirildiği standart değerlendirmede doğal olarak daha düşük görünüyor.
6. **9. aşamadaki bir bulgu tohuma bağlıymış.** 9. aşamada (tek tohum, 42) zaman bilgisiz model B'nin ilk 48 saatinde mevcut modelden anlamlı şekilde iyiydi (+0,037 [0,022, 0,053]). Üç tohuma bakınca bu tutarlı değil: mevcut model 0,013 / 0,012 / 0,054, zaman bilgisiz model 0,041 / 0,049 / 0,018 (tohum 7 / 42 / 123). Bootstrap güven aralığı test hastalarının rastgeleliğini ölçer, eğitimin rastgeleliğini ölçmez; ikisine birden bakmak gerekiyor.

## Ne anlama geliyor?

Kısayolsuz eğitim **aynı hastanede küçük bir bedelle** yapılabiliyor, ama **başka hastaneye taşınmayı düzeltmiyor**: B'nin ilk 48 saatinde dört sürümün tohum ortalamaları 0,009–0,036 aralığında, SIRS 0,023. Yani B'deki zorluğun asıl kaynağı muhtemelen kayıt uzunluğu kısayolu değil, iki hastane arasındaki fark (hasta profili, ölçüm alışkanlıkları; örneğin EtCO2 A'da hiç ölçülmemiş). Bu olumsuz sonuç bir sonraki yönü netleştiriyor: başka hastaneye taşınabilirlik için kısayolu kaldırmak yetmiyor; yeni hastanenin az miktarda verisiyle eşik ya da model ayarı (alan uyarlaması) denenmeli.

Yine de **ilk 48 saatle eğitilen model** gerçek kullanım için daha savunulabilir bir aday: iç testte mevcut modelle aynı sonucu veriyor (0,216 ve 0,220), ama kayıtta neredeyse sadece sepsis hastalarının kaldığı ileri saatleri hiç görmediği için kısayolu öğrenemiyor ve zamana daha az yaslanıyor (bulgu 4). Zaman bilgisini tamamen çıkarmak ise iç testte ~0,015 puan daha kaybettiriyor.
