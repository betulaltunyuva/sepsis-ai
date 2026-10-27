# 5. Derin Öğrenme: GRU ve Nedensel Transformer

## Yaklaşım

LightGBM'e elle hazırlanmış 194 özellik (trendler, klinik skorlar...) veriliyordu. Dizi modellerine ise her saat için sadece **ham** bilgi verildi ve trendleri kendilerinin öğrenmesi beklendi:

- son ölçülen değer (34), bu saatte ölçüldü mü (34), son ölçümden geçen süre (34), yaş/cinsiyet/ünite/süre (7)
- **GRU:** hastanın geçmişini bir hafıza vektöründe özetleyerek saat saat ilerler
- **Nedensel Transformer:** her saat, kendisi ve önceki tüm saatlere dikkat (attention) ile bakar; gelecek saatler maskelenir
- **LightGBM + GRU:** iki modelin logit ortalaması (farklı türde hatalar yapan modelleri birleştirmek)

İki model de geleceği göremez; `tests/test_deep.py` bunu doğrular. Eğitim: saatlik ağırlıklı çapraz entropi, AdamW, val AUPRC ile erken durdurma. Eşik val setinde utility'ye göre seçildi.

## Özet (test setleri, normalize utility)

|                                                   |   İç test |   A → A |   A → B (dış doğrulama) |
|:--------------------------------------------------|----------:|--------:|------------------------:|
| LightGBM (4. hafta, 194 elle hazırlanmış özellik) |     0.451 |   0.422 |                   0.262 |
| GRU (ham dizi)                                    |     0.369 |   0.325 |                   0.164 |
| Nedensel Transformer (ham dizi)                   |     0.365 |   0.38  |                   0.272 |
| LightGBM + GRU ortalaması                         |     0.422 |   0.4   |                   0.266 |

## Ayrıntı: iç test

|                                                   |   utility |   auroc |   auprc |   alarm_orani_% |   threshold |
|:--------------------------------------------------|----------:|--------:|--------:|----------------:|------------:|
| LightGBM (4. hafta, 194 elle hazırlanmış özellik) |     0.451 |   0.852 |   0.125 |          14.031 |       0.028 |
| GRU (ham dizi)                                    |     0.369 |   0.81  |   0.104 |          14.824 |       0.118 |
| Nedensel Transformer (ham dizi)                   |     0.365 |   0.806 |   0.113 |          14.738 |       0.268 |
| LightGBM + GRU ortalaması                         |     0.422 |   0.845 |   0.132 |          13.922 |      -2.819 |

## Ayrıntı: A → B dış doğrulama

|                                                   |   utility |   auroc |   auprc |   alarm_orani_% |   threshold |
|:--------------------------------------------------|----------:|--------:|--------:|----------------:|------------:|
| LightGBM (4. hafta, 194 elle hazırlanmış özellik) |     0.262 |   0.762 |   0.064 |          12.401 |       0.018 |
| GRU (ham dizi)                                    |     0.164 |   0.717 |   0.049 |          10.317 |       0.089 |
| Nedensel Transformer (ham dizi)                   |     0.272 |   0.776 |   0.07  |          12.043 |       0.121 |
| LightGBM + GRU ortalaması                         |     0.266 |   0.768 |   0.066 |           7.663 |      -2.983 |

## Hastane değişince ne kadar kayıp var?

Aynı A modeli, A'nın test hastalarında ve B hastanesinde:

|                                                   |   A→A ile A→B farkı |
|:--------------------------------------------------|--------------------:|
| LightGBM (4. hafta, 194 elle hazırlanmış özellik) |               0.159 |
| GRU (ham dizi)                                    |               0.16  |
| Nedensel Transformer (ham dizi)                   |               0.108 |
| LightGBM + GRU ortalaması                         |               0.134 |

## Yorum

1. **Aynı hastanede LightGBM açık ara önde.** İç testte LightGBM 0.451, GRU 0.369, Transformer 0.365. Bu, tablo verisinde sık görülen bir sonuç: elle hazırlanmış özellikler (trendler, klinik skorlar, ölçüm sıklığı) bu veri boyutunda derin modelin kendi başına öğrenebildiğinden daha güçlü.
2. **Ama başka hastaneye en iyi Transformer taşınıyor.** B hastanesinde Transformer 0.272, LightGBM 0.262, GRU 0.164. Hastane değişince Transformer 0.11 puan kaybediyor; LightGBM 0.16, GRU 0.16. Olası açıklama: LightGBM'in özellikleri ve ağaç bölmeleri A hastanesinin ölçüm alışkanlıklarına (ne sıklıkla tahlil istendiği gibi) daha sıkı uyum sağlıyor.
3. **GRU ile Transformer'ın farkı dikkat çekici.** Aynı girdilerle GRU B'de Transformer'dan çok daha fazla düşüyor (0.16 ve 0.11). Transformer her saatte tüm geçmişe doğrudan bakabiliyor; GRU ise geçmişi tek bir hafıza vektörüne sıkıştırıyor ve bu sıkıştırma A'ya özgü kalıpları ezberlemeye daha açık olabilir.
4. **Birleştirme kazandırmadı.** LightGBM + GRU ortalaması iç testte -0.029, B'de +0.003 puan fark yaratıyor. AUPRC biraz artsa da alarm zamanlaması bozuluyor.
5. **Sınırlılık:** Her model tek bir rastgele tohumla bir kez eğitildi ve güven aralığı hesaplanmadı. 0,01-0,02'lik farklar gürültü olabilir; Transformer'ın B'deki üstünlüğü (0,272 ve 0,262) kesin bir sonuç değil, umut verici bir işaret. Farklı tohumlarla tekrar ve hasta bazlı bootstrap güven aralığı ileride eklenmeli.
