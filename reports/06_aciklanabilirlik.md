# 6a. Açıklanabilirlik: Model Neye Bakıyor?

İç test setinden rastgele 60,000 saat ve tüm 32,583 alarm saati üzerinde LightGBM'in kesin TreeSHAP değerleri.

## Model genel olarak neye bakıyor?

![](figures/shap_onem.png)

Özellik gruplarının toplam etkideki payı:

|               |   pay_% |
|:--------------|--------:|
| Ölçüm geçmişi |    31.5 |
| Değer         |    22.7 |
| Vital trendi  |    20.7 |
| Yatış         |    14.9 |
| Klinik skor   |     7.8 |
| Lab farkı     |     2.4 |

Yatış süresini kodlayan özelliklerin (ICULOS ve ölçüm sayıları) payı: **%12.8** (tek başına ICULOS: %6.0).

## Değerler tahmini nasıl etkiliyor?

![](figures/shap_beeswarm.png)

![](figures/shap_bagimlilik.png)

## Alarm verirken en çok neye dayanıyor?

Her alarm saatinde riski **en çok artıran** özellik sayıldı:

| özellik                                               | grup          |   alarmların_% |
|:------------------------------------------------------|:--------------|---------------:|
| Yoğun bakımdaki saat                                  | Yatış         |           39.6 |
| FiO2 (verilen oksijen) · son ölçümden beri geçen saat | Ölçüm geçmişi |           32.9 |
| Laktat · son ölçümden beri geçen saat                 | Ölçüm geçmişi |            5.3 |
| Hastane yatışından YB'ye geçen süre                   | Yatış         |            5.2 |
| Şok indeksi (nabız/tansiyon)                          | Klinik skor   |            4.6 |
| Ateş · son 6 sa en yüksek                             | Vital trendi  |            4.4 |
| Ateş                                                  | Değer         |            3.8 |
| SOFA artışı (son 24 sa)                               | Klinik skor   |            0.8 |
| Kreatinin                                             | Değer         |            0.8 |
| Lökosit (WBC) · son iki ölçüm farkı                   | Lab farkı     |            0.7 |
| EtCO2 · son ölçümden beri geçen saat                  | Ölçüm geçmişi |            0.5 |
| ALP · son ölçümden beri geçen saat                    | Ölçüm geçmişi |            0.3 |
| SIRS puanı                                            | Klinik skor   |            0.2 |
| Trombosit                                             | Değer         |            0.2 |
| Lökosit (WBC)                                         | Değer         |            0.1 |

Grup bazında:

|               |   alarmların_% |
|:--------------|---------------:|
| Yatış         |           44.7 |
| Ölçüm geçmişi |           39.1 |
| Klinik skor   |            5.6 |
| Değer         |            5.1 |
| Vital trendi  |            4.6 |
| Lab farkı     |            0.8 |

## Gerçek sepsis alarmları ile yanlış alarmlar arasındaki fark

Ortalama SHAP değerleri. Üstte: yanlış alarmları daha çok tetikleyen özellikler; altta: gerçek sepsis hastalarının alarmlarında daha belirgin olanlar.

| özellik                                               |   sepsis_hastası_alarmı |   yanlış_alarm |
|:------------------------------------------------------|------------------------:|---------------:|
| FiO2 (verilen oksijen) · son ölçümden beri geçen saat |                   0.16  |          0.246 |
| Ateş · son 6 sa en yüksek                             |                   0.037 |          0.082 |
| Laktat · son ölçümden beri geçen saat                 |                   0.067 |          0.108 |
| Ateş                                                  |                   0.041 |          0.078 |
| Hastane yatışından YB'ye geçen süre                   |                   0.074 |          0.105 |
| Şok indeksi (nabız/tansiyon)                          |                   0.032 |          0.062 |
| Kalsiyum                                              |                   0.012 |          0.001 |
| Lökosit (WBC) · son iki ölçüm farkı                   |                   0.029 |          0.015 |
| Bikarbonat · ölçüm sayısı                             |                   0.023 |         -0.003 |
| O₂ satürasyonu · ölçüm sayısı                         |                   0.145 |          0.021 |
| Nabız · ölçüm sayısı                                  |                   0.156 |          0.025 |
| Yoğun bakımdaki saat                                  |                   0.953 |          0.133 |

## ⚠️ Veri setinin yapısından gelen bir kısayol

Alarmların büyük kısmında en güçlü gerekçe "yoğun bakımdaki saat". Bunun sebebi veri setinin nasıl oluşturulduğu:

- Sepsis hastalarının kaydı klinik sepsis anından en fazla birkaç saat sonra **kesiliyor** (tam 3 saat sonra: hastaların %64; 2 saat sonra: %27). Bu, yarışmanın skor penceresinin (t_sepsis + 3 sa) bittiği yer.
- Sepsis olmayan hastaların kayıtları ise çoğunlukla 2 günden kısa. Böylece yoğun bakımın ileri saatlerinde kayıtta kalan hastaların büyük kısmı sepsis hastası oluyor:

|   saat |   hâlâ_kayıtta_hasta |   bunların_sepsis_oranı_% |
|-------:|---------------------:|--------------------------:|
|      0 |                40336 |                       7.3 |
|     24 |                29795 |                       6.1 |
|     48 |                 8570 |                      14.2 |
|     72 |                 1030 |                      82.5 |
|     96 |                  694 |                      83.9 |
|    144 |                  346 |                      81.5 |

Model gelecekteki kayıt bitişini göremez, yani bu bir **sızıntı değil**. Ama "uzun süredir kayıtta = sepsis" ilişkisi gerçek bir yoğun bakımdaki fizyolojiden çok bu veri setinin yapısına özgü; başka bir hastanede ya da gerçek kullanımda aynı şekilde çalışmaz.

### Zaman bilgisi çıkarılmış modelin alarm gerekçeleri

4. haftadaki `lgbm_no_time` modeli (ICULOS ve ölçüm sayıları yok) alarm verirken neye dayanıyor?

| özellik                                               | grup          |   alarmların_% |
|:------------------------------------------------------|:--------------|---------------:|
| FiO2 (verilen oksijen) · son ölçümden beri geçen saat | Ölçüm geçmişi |           51.3 |
| Laktat · son ölçümden beri geçen saat                 | Ölçüm geçmişi |           11.6 |
| Ateş                                                  | Değer         |            5.9 |
| SIRS puanı                                            | Klinik skor   |            5.3 |
| Ateş · son 6 sa en yüksek                             | Vital trendi  |            4.5 |
| Hastane yatışından YB'ye geçen süre                   | Yatış         |            4.4 |
| EtCO2 · son ölçümden beri geçen saat                  | Ölçüm geçmişi |            2.2 |
| PTT · son ölçümden beri geçen saat                    | Ölçüm geçmişi |            2.2 |
| Lökosit (WBC) · son iki ölçüm farkı                   | Lab farkı     |            2   |
| SOFA-lite puanı                                       | Klinik skor   |            2   |

Grup bazında:

|               |   alarmların_% |
|:--------------|---------------:|
| Ölçüm geçmişi |           71.7 |
| Klinik skor   |            8.4 |
| Değer         |            7.2 |
| Vital trendi  |            5.2 |
| Yatış         |            4.4 |
| Lab farkı     |            3.1 |

## Yorum

1. **Tam modelin alarmlarının %45'i yatış bilgisine dayanıyor** (en çok ICULOS). Genel skorda zaman bilgisinin katkısı küçük görünse de (4. hafta: 0,451 → 0,419), tek tek alarmlara bakınca model bu kısayola belirgin şekilde yaslanıyor.
2. **Bu kısayol kısmen veri setinin yapısından geliyor** (yukarıdaki tablo). Bu yüzden klinik olarak savunulabilir alarmlar için zaman bilgisi olmayan model daha güvenilir bir aday; skor kaybı ~0,03.
3. **FiO2 ve laktatın ne zaman ölçüldüğü** iki model için de en güçlü sinyallerden: yakın zamanda ölçülmesi (mavi noktalar) riski artırıyor. Yani "hastaya oksijen veriliyor / laktat bakılıyor" bilgisi, yani klinisyenin şüphesi, modelin önemli bir girdisi.
4. **Yanlış alarmlar klinik olarak anlaşılır:** ateş, şok indeksi, FiO2 ve laktat bakılması yanlış alarmlarda da yüksek. Yani yanlış alarm alan hastalar çoğunlukla gerçekten hasta görünen hastalar.
