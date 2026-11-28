# 9. Kısayolun Etkisi: Kayıt Kesilmesinden Etkilenmeyen Değerlendirme

## Neden?

6. haftada bir kısayol bulundu: sepsis olmayan hastaların kayıtlarının %99,4'ü 60 saatten kısa, sepsis hastalarının kayıtları ise sepsis anından ~3 saat sonrasına kadar sürüyor. Bu yüzden ileri saatlerde "hâlâ kayıtta olmak" sepsisi ele veriyor. Bu bölüm, önceki skorların ne kadarının bu durumdan kaynaklandığını ölçüyor.

## Yöntem

1. **Zaman ufku:** Her hastanın sadece ilk *H* saati değerlendirildi (24, 36, 48, 60 saat ve tam kayıt). 48 saatin altında sepsis olmayan hastaların çoğu hâlâ kayıtta olduğu için kısayol çalışamaz. Eşik her ufukta, doğrulama setinin aynı ufkunda yeniden seçildi. Modeller yeniden eğitilmedi.
2. **Saat katmanlı AUROC:** Ayırt etme gücü aynı saat aralığındaki saatler arasında ölçüldü; böylece "hasta kaç saattir yatıyor" bilgisi nötrleşir. Referans olarak sadece saate bakan bir skor kullanıldı.
3. **Güven aralıkları:** 48 saatlik ufukta 1.000 çekilişlik hasta bazlı eşleştirilmiş bootstrap.

Kısa bir ufuk sınavı da değiştirir: penceresinin dışında sepsis gelişen hastalar o pencerede sepsis hastası sayılmaz ve geriye çoğunlukla erken sepsis gelişen, geçmişi kısa hastalar kalır:

**İç test**

| horizon   |   hasta | pencerede sepsis gelişen hasta %   | pozitif saat %   |
|:----------|--------:|:-----------------------------------|:-----------------|
| ilk 24 sa |    6051 | 3,5                                | 1,29             |
| ilk 36 sa |    6051 | 4,0                                | 1,18             |
| ilk 48 sa |    6051 | 4,6                                | 1,19             |
| ilk 60 sa |    6051 | 5,1                                | 1,28             |
| tam kayıt |    6051 | 7,3                                | 1,81             |

**A → B**

| horizon   |   hasta | pencerede sepsis gelişen hasta %   | pozitif saat %   |
|:----------|--------:|:-----------------------------------|:-----------------|
| ilk 24 sa |   20000 | 2,6                                | 1,01             |
| ilk 36 sa |   20000 | 3,2                                | 0,93             |
| ilk 48 sa |   20000 | 3,7                                | 0,95             |
| ilk 60 sa |   20000 | 4,0                                | 1,02             |
| tam kayıt |   20000 | 5,7                                | 1,41             |

## Sonuçlar

![](figures/kisayol_ufuk.png)

### Utility

**İç test**

|                              |   ilk 24 sa |   ilk 36 sa |   ilk 48 sa |   ilk 60 sa |   tam kayıt |
|:-----------------------------|------------:|------------:|------------:|------------:|------------:|
| LightGBM                     |       0,253 |       0,232 |       0,234 |       0,269 |       0,451 |
| LightGBM (zaman bilgisi yok) |       0,256 |       0,210 |       0,212 |       0,248 |       0,419 |
| Nedensel Transformer         |       0,100 |       0,102 |       0,102 |       0,145 |       0,365 |
| GRU                          |       0,191 |       0,166 |       0,162 |       0,179 |       0,369 |
| SIRS (klinik kural)          |       0,047 |       0,009 |       0,008 |       0,011 |       0,083 |

**A → B**

|                              | ilk 24 sa   | ilk 36 sa   | ilk 48 sa   | ilk 60 sa   | tam kayıt   |
|:-----------------------------|:------------|:------------|:------------|:------------|:------------|
| LightGBM                     | 0,001       | 0,028       | 0,012       | 0,047       | 0,262       |
| LightGBM (zaman bilgisi yok) | 0,035       | 0,047       | 0,049       | 0,072       | 0,240       |
| Nedensel Transformer         | −0,005      | 0,012       | 0,024       | 0,054       | 0,272       |
| GRU                          | −0,013      | −0,022      | −0,027      | −0,006      | 0,164       |
| SIRS (klinik kural)          | 0,011       | 0,025       | 0,023       | 0,026       | −0,014      |

### AUROC

**İç test**

|                              |   ilk 24 sa |   ilk 36 sa |   ilk 48 sa |   ilk 60 sa |   tam kayıt |
|:-----------------------------|------------:|------------:|------------:|------------:|------------:|
| LightGBM                     |       0,814 |       0,813 |       0,815 |       0,820 |       0,852 |
| LightGBM (zaman bilgisi yok) |       0,815 |       0,809 |       0,811 |       0,814 |       0,841 |
| Nedensel Transformer         |       0,728 |       0,737 |       0,743 |       0,753 |       0,806 |
| GRU                          |       0,769 |       0,768 |       0,771 |       0,774 |       0,810 |
| SIRS (klinik kural)          |       0,654 |       0,638 |       0,635 |       0,631 |       0,642 |

**A → B**

|                              |   ilk 24 sa |   ilk 36 sa |   ilk 48 sa |   ilk 60 sa |   tam kayıt |
|:-----------------------------|------------:|------------:|------------:|------------:|------------:|
| LightGBM                     |       0,654 |       0,677 |       0,683 |       0,694 |       0,762 |
| LightGBM (zaman bilgisi yok) |       0,667 |       0,690 |       0,699 |       0,704 |       0,756 |
| Nedensel Transformer         |       0,670 |       0,696 |       0,704 |       0,716 |       0,776 |
| GRU                          |       0,637 |       0,632 |       0,635 |       0,650 |       0,717 |
| SIRS (klinik kural)          |       0,636 |       0,639 |       0,641 |       0,648 |       0,665 |

### Saat sabitken ayırt etme gücü

![](figures/kisayol_katmanli_auroc.png)

**İç test**

| saat_aralığı   | pozitif saat %   |   Sadece saat (referans) |   LightGBM |   LightGBM (zaman bilgisi yok) |   Nedensel Transformer |   GRU |   SIRS (klinik kural) |
|:---------------|:-----------------|-------------------------:|-----------:|-------------------------------:|-----------------------:|------:|----------------------:|
| 0–12           | 1,4              |                    0,511 |      0,793 |                          0,799 |                  0,693 | 0,734 |                 0,647 |
| 12–24          | 1,1              |                    0,475 |      0,837 |                          0,833 |                  0,802 | 0,813 |                 0,678 |
| 24–36          | 0,9              |                    0,481 |      0,800 |                          0,789 |                  0,774 | 0,766 |                 0,592 |
| 36–48          | 1,3              |                    0,562 |      0,827 |                          0,820 |                  0,783 | 0,787 |                 0,618 |
| 48–60          | 3,5              |                    0,666 |      0,825 |                          0,783 |                  0,788 | 0,735 |                 0,553 |
| 60+            | 11,7             |                    0,510 |      0,678 |                          0,632 |                  0,640 | 0,661 |                 0,573 |

**A → B**

| saat_aralığı   | pozitif saat %   |   Sadece saat (referans) |   LightGBM |   LightGBM (zaman bilgisi yok) |   Nedensel Transformer |   GRU |   SIRS (klinik kural) |
|:---------------|:-----------------|-------------------------:|-----------:|-------------------------------:|-----------------------:|------:|----------------------:|
| 0–12           | 1,3              |                    0,467 |      0,590 |                          0,603 |                  0,633 | 0,632 |                 0,645 |
| 12–24          | 0,7              |                    0,483 |      0,717 |                          0,740 |                  0,725 | 0,717 |                 0,648 |
| 24–36          | 0,7              |                    0,524 |      0,738 |                          0,765 |                  0,778 | 0,689 |                 0,670 |
| 36–48          | 1,1              |                    0,564 |      0,736 |                          0,748 |                  0,750 | 0,661 |                 0,650 |
| 48–60          | 2,8              |                    0,603 |      0,704 |                          0,681 |                  0,719 | 0,669 |                 0,665 |
| 60+            | 8,6              |                    0,513 |      0,586 |                          0,550 |                  0,576 | 0,591 |                 0,600 |

### İlk 48 saat: güven aralıkları ve karşılaştırmalar

**İç test**

|                              | utility (ilk 48 sa)   |
|:-----------------------------|:----------------------|
| LightGBM                     | 0,234 [0,174, 0,288]  |
| LightGBM (zaman bilgisi yok) | 0,212 [0,141, 0,269]  |
| Nedensel Transformer         | 0,102 [0,049, 0,147]  |
| GRU                          | 0,162 [0,105, 0,215]  |
| SIRS (klinik kural)          | 0,008 [−0,005, 0,023] |

| karşılaştırma                                       | fark [%95 GA]           | sonuç                     |
|:----------------------------------------------------|:------------------------|:--------------------------|
| LightGBM − LightGBM (zaman bilgisi yok)             | 0,023 [−0,006, 0,054]   | ayırt edilemiyor          |
| LightGBM − Nedensel Transformer                     | 0,132 [0,088, 0,173]    | anlamlı şekilde daha iyi  |
| Nedensel Transformer − LightGBM (zaman bilgisi yok) | −0,110 [−0,158, −0,062] | anlamlı şekilde daha kötü |
| LightGBM − SIRS (klinik kural)                      | 0,224 [0,169, 0,280]    | anlamlı şekilde daha iyi  |

**A → B**

|                              | utility (ilk 48 sa)    |
|:-----------------------------|:-----------------------|
| LightGBM                     | 0,012 [−0,017, 0,042]  |
| LightGBM (zaman bilgisi yok) | 0,049 [0,020, 0,076]   |
| Nedensel Transformer         | 0,024 [−0,006, 0,051]  |
| GRU                          | −0,027 [−0,056, 0,002] |
| SIRS (klinik kural)          | 0,023 [0,014, 0,035]   |

| karşılaştırma                                       | fark [%95 GA]           | sonuç                     |
|:----------------------------------------------------|:------------------------|:--------------------------|
| LightGBM − LightGBM (zaman bilgisi yok)             | −0,037 [−0,053, −0,022] | anlamlı şekilde daha kötü |
| LightGBM − Nedensel Transformer                     | −0,011 [−0,035, 0,014]  | ayırt edilemiyor          |
| Nedensel Transformer − LightGBM (zaman bilgisi yok) | −0,026 [−0,050, −0,002] | anlamlı şekilde daha kötü |
| LightGBM − SIRS (klinik kural)                      | −0,012 [−0,041, 0,018]  | ayırt edilemiyor          |

## Bulgular

1. **Gerçekçi değerlendirmede skor yaklaşık yarıya iniyor.** İç testte LightGBM tam kayıtta 0,451, ilk 48 saatte 0,234. Bu düşüşün iki kaynağı var: modelin yatış süresi kısayolu ve sınavın kendisi. Zamanı hiç bilmeyen SIRS kuralı bile 48 saatte 0,008, tam kayıtta 0,083 alıyor: 60. saatten sonra kayıtta neredeyse sadece sepsis hastaları kaldığı için o saatlerde verilen hemen her alarm doğru sayılıyor.
2. **Ayırt etme gücü gerçek.** Saat sabit tutulduğunda (ilk 48 saatin 12'şer saatlik dilimleri) iç testte LightGBM'in AUROC'u 0,793–0,837; sadece saate bakan referans 0,475–0,562. Model sepsis riskini gerçekten fizyolojiden okuyabiliyor; zorlanılan şey utility'nin ödüllendirdiği zamanlama.
3. **Zaman bilgisinin avantajı kısayol dışında kayboluyor, başka hastanede tersine dönüyor.** İlk 48 saatte LightGBM − zaman bilgisiz LightGBM: iç testte 0,023 [−0,006, 0,054] (ayırt edilemiyor), B'de −0,037 [−0,053, −0,022] (anlamlı şekilde daha kötü). Yani yatış süresine dayanan model, kısayolun işlemediği gerçekçi koşullarda başka hastaneye daha kötü taşınıyor.
4. **B hastanesinin ilk 48 saatinde modeller klinik kural seviyesinde.** LightGBM 0,012, zaman bilgisiz LightGBM 0,049, Transformer 0,024, SIRS 0,023. LightGBM − SIRS: −0,012 [−0,041, 0,018] (ayırt edilemiyor). AUROC'ta LightGBM ve Transformer hâlâ önde (LightGBM 0,683, Transformer 0,704; SIRS 0,641, GRU 0,635), ama bu avantaj zamanında alarma dönüşmüyor.
5. **B'deki skorun neredeyse tamamı 60. saatten sonrasından geliyor.** LightGBM B'de ilk 60 saatte 0,047, tam kayıtta 0,262.
6. **İlk saatler en zor kısım.** B'de 0–12. saat diliminde LightGBM'in AUROC'u 0,590, SIRS 0,645: yoğun bakıma yeni gelen hastada model, başka bir hastanede basit klinik kuralın gerisinde kalıyor.
7. **Transformer kısayol dışında da LightGBM'den ayırt edilemiyor.** B'de ilk 48 saatte LightGBM − Transformer: −0,011 [−0,035, 0,014] (ayırt edilemiyor); zaman bilgisiz LightGBM ise Transformer'dan anlamlı şekilde iyi (−0,026 [−0,050, −0,002], Transformer − zaman bilgisiz LightGBM).

## Ne anlama geliyor?

Önceki raporlardaki skorlar (iç test 0,451, B 0,262), bu veri setinin yapısından dolayı iyimser. Kısayolun işlemediği ilk 48 saatte model aynı hastanelerde hâlâ klinik kuralın çok üstünde (0,234 ve 0,008), ama hiç görmediği bir hastanede klinik kural seviyesine iniyor. Bu, PhysioNet 2019 verisiyle yapılan değerlendirmelerin kayıt uzunluğunu hesaba katması gerektiğini gösteriyor.

**Sonraki adım:** Kısayola dayanmayan bir eğitim. Zaman bilgisi olmayan modelin kısayol dışında başka hastaneye daha iyi taşınması (bulgu 3), bunun doğru yön olduğunu düşündürüyor.
