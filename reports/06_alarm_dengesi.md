# 6b. Alarm Dengesi

Utility skoru her saati ayrı sayar ve yanlış alarmı az cezalandırır. Klinikte ise önemli olan **kaç hastanın zamanında yakalandığı** ve **kaç kez boşuna alarm çaldığı**dır. Metrikler:

- `zamaninda_yakalanan_%`: sepsis hastalarından, ideal pencerede (sepsisten 12 sa önce → 3 sa sonra) en az bir alarm alanlar
- `cok_erken_ilk_alarm_%`: sepsis hastalarından, ilk alarmı 12 saatten daha erken gelenler
- `yanlis_alarm_hasta_%`: sepsis olmayan hastalardan en az bir alarm alanlar
- `yeni_alarm_gunluk`: hasta-günü başına yeni başlayan alarm (hemşirenin duyduğu alarm sayısı)
- `alarm_saati_gunluk`: hasta-günü başına alarm durumunda geçen saat

## Alarm kuralları (eşik: val setinde utility'ye göre)

### İç test

| kural                                        |   utility |   zamaninda_yakalanan_% |   cok_erken_ilk_alarm_% |   yanlis_alarm_hasta_% |   yeni_alarm_gunluk |   alarm_saati_gunluk |
|:---------------------------------------------|----------:|------------------------:|------------------------:|-----------------------:|--------------------:|---------------------:|
| LightGBM · Ham skor                          |     0.451 |                  82.273 |                  57.5   |                 30.244 |               0.469 |                3.368 |
| LightGBM · 3 sa ortalama                     |     0.45  |                  80.227 |                  56.364 |                 28.07  |               0.331 |                3.61  |
| LightGBM · 2 sa üst üste                     |     0.446 |                  80.455 |                  54.773 |                 29.05  |               0.367 |                3.369 |
| LightGBM · 3 sa üst üste                     |     0.438 |                  80     |                  54.318 |                 27.5   |               0.318 |                3.263 |
| LightGBM (zaman bilgisi yok) · Ham skor      |     0.419 |                  88.182 |                  59.773 |                 37.836 |               0.611 |                4.486 |
| LightGBM (zaman bilgisi yok) · 3 sa ortalama |     0.417 |                  84.773 |                  57.273 |                 32.579 |               0.398 |                4.362 |
| LightGBM (zaman bilgisi yok) · 2 sa üst üste |     0.416 |                  86.818 |                  57.045 |                 35.199 |               0.466 |                4.292 |
| LightGBM (zaman bilgisi yok) · 3 sa üst üste |     0.406 |                  84.773 |                  55.227 |                 33.114 |               0.398 |                4.055 |

### A → B

| kural                                        |   utility |   zamaninda_yakalanan_% |   cok_erken_ilk_alarm_% |   yanlis_alarm_hasta_% |   yeni_alarm_gunluk |   alarm_saati_gunluk |
|:---------------------------------------------|----------:|------------------------:|------------------------:|-----------------------:|--------------------:|---------------------:|
| LightGBM · Ham skor                          |     0.262 |                  69.002 |                  49.037 |                 35.741 |               0.48  |                2.976 |
| LightGBM · 3 sa ortalama                     |     0.253 |                  65.937 |                  47.198 |                 32.363 |               0.333 |                3.159 |
| LightGBM · 2 sa üst üste                     |     0.261 |                  65.061 |                  46.322 |                 30.115 |               0.331 |                2.743 |
| LightGBM · 3 sa üst üste                     |     0.255 |                  60.333 |                  43.958 |                 25.554 |               0.255 |                2.487 |
| LightGBM (zaman bilgisi yok) · Ham skor      |     0.24  |                  63.222 |                  44.046 |                 25.156 |               0.385 |                2.293 |
| LightGBM (zaman bilgisi yok) · 3 sa ortalama |     0.239 |                  56.83  |                  38.091 |                 18.602 |               0.219 |                2.084 |
| LightGBM (zaman bilgisi yok) · 2 sa üst üste |     0.231 |                  60.595 |                  41.944 |                 23.168 |               0.288 |                2.25  |
| LightGBM (zaman bilgisi yok) · 3 sa üst üste |     0.224 |                  59.545 |                  40.368 |                 23.009 |               0.256 |                2.277 |

## Çalışma noktaları: yanlış alarmı sınırlamak

Eşik val setinde "yanlış alarm alan hasta oranı en fazla %10 / %20 olsun" diye seçildi.

### İç test

| çalışma noktası                                   |   utility |   zamaninda_yakalanan_% |   cok_erken_ilk_alarm_% |   yanlis_alarm_hasta_% |   yeni_alarm_gunluk |   alarm_saati_gunluk |
|:--------------------------------------------------|----------:|------------------------:|------------------------:|-----------------------:|--------------------:|---------------------:|
| LightGBM · utility'ye göre                        |     0.451 |                  82.273 |                  57.5   |                 30.244 |               0.469 |                3.368 |
| LightGBM · yanlış alarm ≤ 10%                     |     0.321 |                  56.364 |                  36.136 |                  9.41  |               0.186 |                1.206 |
| LightGBM · yanlış alarm ≤ 20%                     |     0.407 |                  71.591 |                  48.864 |                 19.194 |               0.324 |                2.197 |
| LightGBM (zaman bilgisi yok) · utility'ye göre    |     0.419 |                  88.182 |                  59.773 |                 37.836 |               0.611 |                4.486 |
| LightGBM (zaman bilgisi yok) · yanlış alarm ≤ 10% |     0.252 |                  51.818 |                  31.818 |                  9.196 |               0.177 |                0.985 |
| LightGBM (zaman bilgisi yok) · yanlış alarm ≤ 20% |     0.344 |                  69.773 |                  46.136 |                 19.569 |               0.34  |                2.053 |

### A → B

| çalışma noktası                                   |   utility |   zamaninda_yakalanan_% |   cok_erken_ilk_alarm_% |   yanlis_alarm_hasta_% |   yeni_alarm_gunluk |   alarm_saati_gunluk |
|:--------------------------------------------------|----------:|------------------------:|------------------------:|-----------------------:|--------------------:|---------------------:|
| LightGBM · utility'ye göre                        |     0.262 |                  69.002 |                  49.037 |                 35.741 |               0.48  |                2.976 |
| LightGBM · yanlış alarm ≤ 10%                     |     0.217 |                  39.317 |                  28.021 |                  4.507 |               0.096 |                1.045 |
| LightGBM · yanlış alarm ≤ 20%                     |     0.244 |                  46.585 |                  33.012 |                  9.423 |               0.142 |                1.36  |
| LightGBM (zaman bilgisi yok) · utility'ye göre    |     0.24  |                  63.222 |                  44.046 |                 25.156 |               0.385 |                2.293 |
| LightGBM (zaman bilgisi yok) · yanlış alarm ≤ 10% |     0.155 |                  33.1   |                  22.417 |                  4.407 |               0.086 |                0.801 |
| LightGBM (zaman bilgisi yok) · yanlış alarm ≤ 20% |     0.199 |                  43.17  |                  28.371 |                  8.988 |               0.146 |                1.135 |

![](figures/alarm_dengesi.png)

## Yorum

1. **Utility'ye göre seçilen eşik çok alarm veriyor.** Tam modelde sepsis olmayan hastaların %30 kadarı en az bir yanlış alarm alıyor; hasta-günü başına 0.5 yeni alarm çalıyor.
2. **En iyi denge "3 sa ortalama" kuralında.** Yeni alarm sayısı (hasta-günü başına) 0.47 → 0.33 (%29 azalma), utility neredeyse aynı (0.451 → 0.450). "3 sa üst üste" alarmları biraz daha azaltıyor (0.32) ama utility'den daha çok kaybettiriyor (0.438). Tek saatlik sıçramaları yumuşatmak, kesik kesik çalan alarmları birleştiriyor.
3. **Sepsis hastalarının yarısından fazlasında ilk alarm çok erken** (%57: sepsisten 12 saatten daha önce). Bu hastaların bir kısmı zaten ağır durumda yatıyor olabilir; ama klinikte "12 saatten önce gelen alarm" pek eyleme dönüşmez. Hiçbir basit kural bunu çözmüyor; daha iyi zamanlama modelin kendisinde iyileştirme gerektirir.
4. **B hastanesinde eşikler yine kayıyor.** A'da "yanlış alarm ≤ %10" diye seçilen eşik B'de %4.5 yanlış alarm veriyor, ama zamanında yakalama %39 seviyesine düşüyor. Zaman bilgisi olmayan model B'de daha az yanlış alarm veriyor (%25; tam modelde %36). Gerçek kullanımda eşiğin her hastanede yeniden ayarlanması gerekir.
5. **Yanlış alarmı %10 ile sınırlamak:** zamanında yakalanan sepsis hastası %82 → %56, utility 0.321. Hangi noktanın seçileceği klinik bir karar: kaçırılan sepsisin bedeli ile alarm yorgunluğunun bedeli arasındaki denge.
6. **Zaman bilgisi olmayan model** utility'ye göre seçilen eşikte %88 zamanında yakalıyor, %38 yanlış alarm veriyor. Alarm gerekçeleri klinik olarak daha anlamlı olduğu için (bkz. 06_aciklanabilirlik.md) panelde iki model de gösteriliyor.
