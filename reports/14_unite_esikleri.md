# 14. Ünite Bazında Alarm Eşiği

## Soru

12. aşamada A'da eğitilen model, B hastanesinde dahili yoğun bakım hastalarına aynı AUROC'la çok daha fazla yanlış alarm veriyordu. 13. aşama, ünite alanlarını modelden çıkarmanın bu farkı kapatmadığını, alarmları üniteler arasında yer değiştirdiğini gösterdi. Geriye kalan açıklama, bütün ünitelere **tek bir alarm eşiği** uygulanması. Bu aşamanın sorusu: **Model aynı kalırken her yoğun bakım tipine ayrı eşik seçmek alarm yükünü dengeler mi, utility'yi artırır mı, ve bunun için ne kadar yerel veri gerekir?**

## Yöntem

- Model değişmez (ana LightGBM, 194 özellik); sadece alarm eşiği değişir. Üç eşik kuralı:
  - **Tek eşik:** bugünkü durum; utility'yi en yüksek yapan tek eşik.
  - **Ünite bazında eşik:** dahili YBÜ, cerrahi YBÜ ve ünitesi kayıtlı olmayanlar için utility'yi en yüksek yapan ayrı eşikler. Ham utility hastalar üzerinde toplandığı için bu, toplam utility'yi de en yüksek yapar. Seçim verisinde 10'dan az sepsis hastası olan ünite tek eşiği alır.
  - **Eşit yanlış alarm:** her ünitede sepsis olmayan hastaların yanlış alarm oranını, tek eşiğin genel oranına eşitleyen eşikler. Utility'yi değil, alarm yükünün eşitliğini hedefler.
- Eşiğin seçildiği veri:
  - **İç test:** iç doğrulama seti (iki hastane) → iç test seti.
  - **A → B, (A):** A'nın doğrulama seti; B'den hiç veri kullanılmaz.
  - **A → B, (B):** B'nin uyarlama havuzundan N hasta (11. aşamanın bölmesi ve aynı örnekleri: N = 1.000, 2.500 ve 5.000 için 5 tekrar, 10.000 = havuzun tamamı).
- Değerlendirme: iç test (6.051 hasta) ve B'nin ayrılmış test yarısı (10.000 hasta; dahili YBÜ 3.463. cerrahi YBÜ 3.468. ünite kayıtlı değil 3.069). Hepsi tam kayıtta.
- Her şey 3 tohumla (42, 7, 123) tekrarlandı. Tohum 42'de stratejiler hasta bazlı eşleştirilmiş bootstrap (1000 çekiliş) ile karşılaştırıldı; en iyi ve en kötü ünite arasındaki farkın güven aralığı bağımsız bootstrap'lerin farkıyla hesaplandı.

## Sonuçlar

![](figures/readme/tr/unit_thresholds.png)

### A → B (3 tohumun ortalaması ± std; B'de seçilen eşikler N = 10.000)

| eşik kuralı            | utility       | zamanında yakalanan   | yanlış alarm: Dahili YBÜ   | yanlış alarm: Cerrahi YBÜ   | yanlış alarm: Ünite kayıtlı değil   | yanlış alarm farkı (en çok − en az)   | utility: Dahili YBÜ   | utility: Cerrahi YBÜ   | utility: Ünite kayıtlı değil   |
|:-----------------------|:--------------|:----------------------|:---------------------------|:----------------------------|:------------------------------------|:--------------------------------------|:----------------------|:-----------------------|:-------------------------------|
| Tek eşik (A)           | 0,274 ± 0,014 | %67                   | %43                        | %35                         | %18                                 | 25 puan                               | 0,154                 | 0,312                  | 0,360                          |
| Ünite bazında eşik (A) | 0,270 ± 0,012 | %62                   | %44                        | %12                         | %17                                 | 32 puan                               | 0,151                 | 0,304                  | 0,358                          |
| Eşit yanlış alarm (A)  | 0,244 ± 0,004 | %69                   | %27                        | %69                         | %14                                 | 55 puan                               | 0,175                 | 0,219                  | 0,353                          |
| Tek eşik (B)           | 0,277 ± 0,014 | %64                   | %38                        | %30                         | %14                                 | 24 puan                               | 0,163                 | 0,316                  | 0,354                          |
| Ünite bazında eşik (B) | 0,274 ± 0,012 | %65                   | %43                        | %26                         | %13                                 | 30 puan                               | 0,156                 | 0,317                  | 0,351                          |
| Eşit yanlış alarm (B)  | 0,286 ± 0,014 | %65                   | %30                        | %27                         | %28                                 | 3 puan                                | 0,173                 | 0,317                  | 0,374                          |

### İç test (3 tohumun ortalaması ± std)

| eşik kuralı        | utility       | zamanında yakalanan   | yanlış alarm: Dahili YBÜ   | yanlış alarm: Cerrahi YBÜ   | yanlış alarm: Ünite kayıtlı değil   | yanlış alarm farkı (en çok − en az)   | utility: Dahili YBÜ   | utility: Cerrahi YBÜ   | utility: Ünite kayıtlı değil   |
|:-------------------|:--------------|:----------------------|:---------------------------|:----------------------------|:------------------------------------|:--------------------------------------|:----------------------|:-----------------------|:-------------------------------|
| Tek eşik           | 0,440 ± 0,010 | %82                   | %38                        | %21                         | %32                                 | 17 puan                               | 0,432                 | 0,380                  | 0,473                          |
| Ünite bazında eşik | 0,442 ± 0,009 | %82                   | %40                        | %16                         | %34                                 | 24 puan                               | 0,435                 | 0,380                  | 0,477                          |
| Eşit yanlış alarm  | 0,431 ± 0,003 | %81                   | %30                        | %30                         | %29                                 | 1 puan                                | 0,416                 | 0,366                  | 0,472                          |

### B'de yerel örnek büyüklüğüne göre (3 tohum × tekrarların ortalaması ± std)

YA farkı: en çok ve en az yanlış alarm alan ünite arasındaki fark (yüzde puanı).

| B hastası (N)   | utility: Tek eşik (B)   | utility: Ünite bazında eşik (B)   | utility: Eşit yanlış alarm (B)   | YA farkı: Tek eşik (B)   | YA farkı: Ünite bazında eşik (B)   | YA farkı: Eşit yanlış alarm (B)   |
|:----------------|:------------------------|:----------------------------------|:---------------------------------|:-------------------------|:-----------------------------------|:----------------------------------|
| 1.000           | 0,270 ± 0,014           | 0,257 ± 0,028                     | 0,281 ± 0,015                    | 21 puan                  | 32 puan                            | 5 puan                            |
| 2.500           | 0,276 ± 0,011           | 0,268 ± 0,014                     | 0,286 ± 0,011                    | 21 puan                  | 28 puan                            | 3 puan                            |
| 5.000           | 0,277 ± 0,011           | 0,274 ± 0,015                     | 0,286 ± 0,012                    | 23 puan                  | 27 puan                            | 4 puan                            |
| 10.000          | 0,277 ± 0,014           | 0,274 ± 0,012                     | 0,286 ± 0,014                    | 24 puan                  | 30 puan                            | 3 puan                            |

### Seçilen eşikler (tohum 42)

| düzen   | eşik kuralı            | Dahili YBÜ   | Cerrahi YBÜ   | Ünite kayıtlı değil   |
|:--------|:-----------------------|:-------------|:--------------|:----------------------|
| iç test | Tek eşik               | 0,028        | 0,028         | 0,028                 |
| iç test | Ünite bazında eşik     | 0,026        | 0,029         | 0,027                 |
| iç test | Eşit yanlış alarm      | 0,035        | 0,019         | 0,030                 |
| A → B   | Tek eşik (A)           | 0,018        | 0,018         | 0,018                 |
| A → B   | Ünite bazında eşik (A) | 0,017        | 0,035         | 0,023                 |
| A → B   | Eşit yanlış alarm (A)  | 0,026        | 0,010         | 0,021                 |
| A → B   | Tek eşik (B)           | 0,020        | 0,020         | 0,020                 |
| A → B   | Ünite bazında eşik (B) | 0,020        | 0,022         | 0,022                 |
| A → B   | Eşit yanlış alarm (B)  | 0,025        | 0,022         | 0,014                 |

### Tohum 42: güven aralıkları ve eşleştirilmiş farklar

**A → B**

| eşik kuralı            | utility [%95 GA]     |
|:-----------------------|:---------------------|
| Tek eşik (A)           | 0,270 [0,233, 0,307] |
| Ünite bazında eşik (A) | 0,266 [0,229, 0,302] |
| Eşit yanlış alarm (A)  | 0,241 [0,201, 0,278] |
| Tek eşik (B)           | 0,274 [0,239, 0,311] |
| Ünite bazında eşik (B) | 0,273 [0,237, 0,311] |
| Eşit yanlış alarm (B)  | 0,286 [0,250, 0,324] |

| karşılaştırma                         | fark [%95 GA]          | sonuç                    |
|:--------------------------------------|:-----------------------|:-------------------------|
| Ünite bazında eşik (A) − Tek eşik (A) | −0,004 [−0,015, 0,007] | ayırt edilemiyor         |
| Tek eşik (B) − Tek eşik (A)           | +0,005 [−0,001, 0,010] | ayırt edilemiyor         |
| Ünite bazında eşik (B) − Tek eşik (B) | −0,001 [−0,004, 0,002] | ayırt edilemiyor         |
| Eşit yanlış alarm (B) − Tek eşik (B)  | +0,013 [0,003, 0,022]  | anlamlı şekilde daha iyi |
| Ünite bazında eşik (B) − Tek eşik (A) | +0,004 [−0,002, 0,010] | ayırt edilemiyor         |

**İç test**

| eşik kuralı        | utility [%95 GA]     |
|:-------------------|:---------------------|
| Tek eşik           | 0,451 [0,414, 0,489] |
| Ünite bazında eşik | 0,453 [0,415, 0,492] |
| Eşit yanlış alarm  | 0,432 [0,395, 0,470] |

| karşılaştırma                 | fark [%95 GA]           | sonuç                     |
|:------------------------------|:------------------------|:--------------------------|
| Ünite bazında eşik − Tek eşik | +0,002 [−0,002, 0,007]  | ayırt edilemiyor          |
| Eşit yanlış alarm − Tek eşik  | −0,018 [−0,031, −0,006] | anlamlı şekilde daha kötü |

### En iyi ve en kötü ünite arasındaki utility farkı (tohum 42)

| düzen   | eşik kuralı            | en iyi − en kötü ünite            | fark [%95 GA]         | sonuç            |
|:--------|:-----------------------|:----------------------------------|:----------------------|:-----------------|
| iç test | Tek eşik               | Ünite kayıtlı değil − Cerrahi YBÜ | 0,088 [−0,010, 0,199] | ayırt edilemiyor |
| iç test | Ünite bazında eşik     | Ünite kayıtlı değil − Cerrahi YBÜ | 0,091 [−0,008, 0,201] | ayırt edilemiyor |
| iç test | Eşit yanlış alarm      | Ünite kayıtlı değil − Cerrahi YBÜ | 0,097 [0,001, 0,215]  | anlamlı          |
| A → B   | Tek eşik (A)           | Ünite kayıtlı değil − Dahili YBÜ  | 0,224 [0,131, 0,325]  | anlamlı          |
| A → B   | Ünite bazında eşik (A) | Ünite kayıtlı değil − Dahili YBÜ  | 0,219 [0,125, 0,323]  | anlamlı          |
| A → B   | Eşit yanlış alarm (A)  | Ünite kayıtlı değil − Dahili YBÜ  | 0,177 [0,085, 0,269]  | anlamlı          |
| A → B   | Tek eşik (B)           | Ünite kayıtlı değil − Dahili YBÜ  | 0,197 [0,105, 0,295]  | anlamlı          |
| A → B   | Ünite bazında eşik (B) | Ünite kayıtlı değil − Dahili YBÜ  | 0,196 [0,105, 0,293]  | anlamlı          |
| A → B   | Eşit yanlış alarm (B)  | Ünite kayıtlı değil − Dahili YBÜ  | 0,201 [0,112, 0,288]  | anlamlı          |
## Bulgular

Yanlış alarm oranları dahili YBÜ / cerrahi YBÜ / ünite kayıtlı değil sırasıyla verilmiştir.

1. **Utility'yi en yüksek yapan ünite eşikleri hiçbir düzende işe yaramıyor.** İç testte +0,002 [−0,002, 0,007], B'de A'nın eşikleriyle −0,004 [−0,015, 0,007], B'nin kendi verisiyle −0,001 [−0,004, 0,002] (tohum 42; hepsi ayırt edilemiyor). Küçük örnekte zararlı: N = 1.000 B hastasıyla utility 0,257, tek eşikle 0,270. Alarm yükünü de dengelemiyor: üniteler arası yanlış alarm farkı 24 puandan 30 puana çıkıyor. Utility ölçütü yanlış alarmı az cezalandırdığı için, onu en yüksek yapan eşik yükü eşitlemeye çalışmıyor; ünite başına daha az veriyle seçildiği için de gürültülü.
2. **"Eşit yanlış alarm" kuralı, yerel veriyle hem dengeliyor hem biraz iyileştiriyor.** B'nin verisiyle seçildiğinde yanlış alarmlar %38 / %30 / %14 → %30 / %27 / %28; fark 24 puandan 3 puana iniyor. Genel yanlış alarm oranı (%28 → %28) ve zamanında yakalama (%64 → %65) neredeyse aynı kalırken utility 0,277 → 0,286 (3 tohum ortalaması). Tohum 42'de fark +0,013 [0,003, 0,022] (anlamlı); üç tohumun hepsinde artış var (+0,009, +0,012, +0,008). N = 1.000 B hastası bile yetiyor: yanlış alarm farkı 5 puan, utility 0,281 (tek eşikle 0,270).
3. **Aynı kural A'nın verisiyle seçilirse ters tepiyor.** A'da eşitlenen eşikler B'de yanlış alarmları %27 / %69 / %14 yapıyor; cerrahi YBÜ'de alarm yükü ikiye katlanıyor, utility 0,274 → 0,244. Ünitelerin skor dağılımı hastaneden hastaneye değişiyor; eşitleme mutlaka yerel veriyle yapılmalı.
4. **Ünitelerin utility farkı kapanmıyor.** Eşit yanlış alarmla dahili YBÜ'nün utility'si 0,163 → 0,173 artıyor, ama ünitesi kayıtlı olmayanlar da 0,354 → 0,374 artıyor. Tohum 42'de en iyi ve en kötü ünite arasındaki fark 0,197 [0,105, 0,295] → 0,201 [0,112, 0,288]. Dahili YBÜ'de sepsis daha zor yakalanıyor (aynı yanlış alarm oranında zamanında yakalama %58, diğerlerinde %64 ve %72); bu fark eşikle değil, ancak daha iyi bir modelle kapanabilir.
5. **Kendi hastanesinde tek eşik yeterli.** İç testte eşit yanlış alarm kuralı utility'yi −0,018 [−0,031, −0,006] düşürüyor (anlamlı); yanlış alarm farkı 17 puandan 1 puana iniyor. Yani eşitlik, eğitim hastanesinde küçük bir bedelle, yeni hastanede ise bedelsiz alınıyor.

## Ne anlama geliyor?

- **13. aşamanın tahmini doğrulandı, ama beklenen yoldan değil.** Alarm yükünün ünitelere dengesiz dağılması gerçekten tek eşikten geliyor ve ünite bazında eşikle düzeltilebiliyor. Ama utility'yi en yüksek yapmaya çalışan eşik bunu yapmıyor; işe yarayan, hedefi doğrudan "her ünitede aynı yanlış alarm oranı" koyan kural.
- **Seçim verisinde en iyi olan, testte en iyi değil.** Ünite bazında utility'yi en yüksek yapan eşikler, seçildikleri örnekte tanım gereği en iyisi; ama yeni hastalarda eşit yanlış alarm kuralından kötü. Utility eşiğe göre düz ve gürültülü bir eğri; sepsis olmayan hastaların skor dağılımına bağlanan kural ise daha kararlı. Bu, bir tür düzenlileştirme gibi çalışıyor.
- **Pratik öneri:** Yeni bir hastanede ~1.000 yerel hastayla, her yoğun bakım tipinde yanlış alarm oranını eşitleyen eşikler seçilebilir. Bu, 11. aşamadaki ince ayar (~5.000 hasta) ve 12. aşamadaki yeniden kalibrasyonla birlikte uygulanabilecek ucuz bir adım. Ünitesi kayıtlı olmayan hasta, "ünite kayıtlı değil" grubunun eşiğini alır. (Panel şimdilik tek eşik kullanıyor.)
- **Sınır:** Eşik, ünitelerin farklı zorluğunu düzeltmiyor. Dahili YBÜ'de sepsisi daha erken yakalamak için model tarafında bir iyileştirme gerekiyor.

**Sınırlılıklar:** Sadece LightGBM ve sadece tam kayıt incelendi; ilk 48 saatte B'de model SIRS'ten iyi olmadığı için (9. aşama) eşik oyunları anlamlı değil. Eşitlenen hedef, tek eşiğin genel yanlış alarm oranı; başka hedefler denenmedi. Utility farkları küçük (~0,01) ve birden çok karşılaştırma yapıldı; sonuç üç tohumda ve dört örnek büyüklüğünde tutarlı olduğu için güvenilir görünüyor. "Ünite kayıtlı değil" bir yoğun bakım tipi değil, bir kayıt durumu; gerçek kullanımda bu grubun bileşimi hastaneye göre değişir.
