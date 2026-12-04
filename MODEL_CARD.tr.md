# Model Kartı: SepsisAI LightGBM erken uyarı modeli

[🇬🇧 English](MODEL_CARD.md) · 🇹🇷 Türkçe

SepsisAI'ın ana modelinin ne olduğunu, neyle test edildiğini, nerede işe yarayıp nerede yaramadığını ve ne için kullanılmaması gerektiğini tek sayfada özetler. *Model Cards for Model Reporting* (Mitchell ve ark., 2019) yapısını izler. Her sayı [`reports/`](reports/) klasöründeki bir rapora dayanır.

> [!WARNING]
> **Sadece araştırma amaçlıdır.** Bu model hiçbir zaman ileriye dönük (prospektif) ya da klinik bir ortamda değerlendirilmedi; hastalarla ilgili karar vermek için kullanılmamalıdır.

---

## 1. Model bilgileri

| | |
|---|---|
| **Geliştiren** | Betül ALTUNYUVA |
| **Sürüm / tarih** | 14. aşama, Aralık 2026 |
| **Tür** | Gradient boosting karar ağaçları (LightGBM 4.7, ikili sınıflandırma) |
| **Girdi** | Yoğun bakımdaki her saat için, yalnızca o saate kadarki veriden hesaplanan 194 özellik: son değerler, ölçüm geçmişi, 6 saatlik vital bulgu eğilimleri, laboratuvar değişimleri, klinik skorlar (SIRS, qSOFA, kısmi SOFA) ve yatış bilgileri ([3. rapor](reports/03_ozellikler.md)) |
| **Çıktı** | Her saat bir risk skoru; skor, doğrulama verisinde seçilen eşiği geçince alarm |
| **Eğitim** | Doğrulama AUPRC'sine göre erken durdurma (iç model 120 ağaç, A hastanesi modeli 210 ağaç); öğrenme oranı 0,05, 63 yaprak; sınıf ağırlıklandırması yok |
| **Sürümler** | `lgbm_internal` (iki hastaneyle eğitildi), `lgbm_external` (sadece A hastanesi), ayrıca hastaneye uyarlamada kullanılan "sadece ilk 48 sa ile eğitim" modeli ([10. rapor](reports/10_kisayolsuz_egitim.md)) |
| **Açıklamalar** | Her alarm için kesin TreeSHAP; panel her saatin en önemli gerekçelerini gösterir ([6. rapor](reports/06_aciklanabilirlik.md)) |
| **Lisans** | Kod: MIT. Veri ve türetilmiş dosyalar: ODbL v1.0 ([LICENSE](LICENSE)) |

## 2. Kullanım amacı

- **Asıl kullanım:** Erken sepsis tahmini, kısayol öğrenme, hastane değişimi, kalibrasyon ve alarm yorgunluğu üzerine araştırma ve eğitim.
- **Hedef kullanıcılar:** Klinik makine öğrenmesi alanındaki öğrenciler ve araştırmacılar.
- **Kapsam dışı:**
  - gerçek hastalar için her türlü klinik karar, triyaj ya da uyarı;
  - yerel doğrulama, yeniden kalibrasyon ve ince ayar yapılmadan, eğitim verisindeki iki hastane dışında kullanım (6. ve 7. bölümler);
  - yetişkin yoğun bakım dışındaki hasta grupları ya da saatlik vital bulguların kaydedilmediği ortamlar.

## 3. Eğitim ve değerlendirme verisi

[PhysioNet / Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/) açık eğitim verisi: ABD'deki iki hastaneden 40.336 yetişkin yoğun bakım hastası (A: 20.336, %8,8 sepsis; B: 20.000, %5,7 sepsis), 1,55 milyon saatlik satır, 40 değişken. Etiket, Sepsis-3'e göre belirlenen sepsis anından 6 saat önce pozitif olur.

| Düzen | Eğitim | Eşiğin seçildiği veri | Test |
|---|---|---|---|
| İç test | 28.235 hasta (%70, iki hastane) | 6.050 doğrulama hastası | 6.051 test hastası |
| A → A | A hastanesinden 14.235 hasta | A'dan 3.050 hasta | A'nın ayrılmış 3.051 hastası |
| A → B | aynı A modeli | aynı | B hastanesinin 20.000 hastasının tamamı |

Bölmeler hasta bazlı, hastane ve sepsis durumuna göre tabakalı; [`splits/`](splits/) klasöründe sabit.

## 4. Ölçütler

- **Normalize utility** (yarışmanın resmi ölçütü): sepsisten 12–6 saat önceki alarmları ödüllendirir, geç ve yanlış alarmları cezalandırır. 1 = kusursuz, 0 = hiç alarm vermemek.
- Saat bazında **AUROC / AUPRC**.
- **Alarm yükü:** zamanında alarm alan sepsis hastası oranı, en az bir alarm alan sepsis olmayan hasta oranı, hasta-günü başına yeni alarm.
- **Kalibrasyon:** beklenen/gözlenen oranı (E/O), kalibrasyon eğimi, Brier skoru, ECE.
- **Belirsizlik:** hasta bazlı bootstrap ile %95 güven aralıkları; önemli sonuçlar üç farklı tohumla tekrarlandı.

## 5. Performans

**Tam kayıt** ([8. rapor](reports/08_sonuclar.md)):

| | İç test | A → A | A → B |
|---|:---:|:---:|:---:|
| Utility [%95 GA] | **0,451** [0,414, 0,489] | 0,422 [0,374, 0,468] | 0,262 [0,237, 0,290] |
| AUROC | 0,852 | 0,822 | 0,762 |
| SIRS (klinik kural), utility | 0,083 | 0,053 | −0,014 |

**Her yatışın ilk 48 saati** (kayıt uzunluğu kısayolunun çalışamadığı dilim; [9. rapor](reports/09_kisayol_etkisi.md)): iç testte utility **0,234**, B hastanesinde **0,012**. B'deki skor SIRS'ten (0,023) ayırt edilemiyor.

**Alarm yükü**, varsayılan eşikte, iç test ([7. rapor](reports/06_alarm_dengesi.md)): sepsis hastalarının %82'si ideal pencerede alarm alıyor; sepsis olmayan hastaların %30'u en az bir yanlış alarm alıyor; sepsis hastalarının %57'sinde ilk alarm 12 saatten daha erken; hasta-günü başına 0,47 yeni alarm (3 saatlik ortalama kuralıyla 0,33).

**Kalibrasyon**, ilk 48 saat ([12. rapor](reports/12_kalibrasyon_alt_gruplar.md)):

| | İç test | A → A | A → B |
|---|:---:|:---:|:---:|
| E/O [%95 GA] | 0,98 [0,88, 1,12] | 0,83 [0,72, 1,00] | 0,72 [0,67, 0,79] |
| Eğim [%95 GA] | 1,05 [0,98, 1,13] | 0,83 [0,73, 0,93] | 0,66 [0,60, 0,73] |

## 6. Etkenler ve alt gruplar

Yaş, cinsiyet, yoğun bakım tipi ve hastaneye göre değerlendirildi ([12. rapor](reports/12_kalibrasyon_alt_gruplar.md)):

- **Yaş ve cinsiyet:** İç testte anlamlı utility farkı yok. En düşük grup 80 yaş üstü (0,371 ve 0,485; fark 0,114 [−0,002, 0,230]).
- **Yoğun bakım tipi:** B hastanesinde dahili YBÜ hastalarında utility 0,178, ünitesi kayıtlı olmayanlarda 0,312 (fark 0,134 [0,069, 0,199]); AUROC aynı. Sepsis olmayan hastaların %46'sı ve %20'si alarm alıyor. Ünite bilgisi modelin girdisi ve A hastanesindeki hastaların yaklaşık yarısında kayıtlı değil; ama onsuz yeniden eğitmek farkı kapatmadı: yanlış alarmlar dahili YBÜ'den cerrahi YBÜ'ye kaydı, fark sadece 0,115'ten 0,093'e indi (3 tohum ortalaması; [13. rapor](reports/13_unite_bilgisi.md)). Asıl sorun tüm yoğun bakım tiplerine tek bir eşik uygulanması: ~1.000 yerel hastayla, her üniteye aynı yanlış alarm oranını veren eşikler seçilince üniteler arası yanlış alarm farkı 24 puandan 3 puana iniyor, utility de biraz artıyor (0,277 → 0,286; [14. rapor](reports/14_unite_esikleri.md)). Dahili YBÜ'de sepsis yine daha az zamanında yakalanıyor (%58; diğerlerinde %64–72).
- **Hastane:** En büyük etken. Görülmemiş hastanede hem performans hem kalibrasyon belirgin şekilde düşüyor.
- **Verisi olmayanlar:** Etnik köken, sigorta, sosyoekonomik durum. Cinsiyet ikili kodlanmış.

## 7. Bilinen başarısızlık durumları

1. **Kayıt uzunluğu kısayolu.** Bu veri setinde sepsis hastalarının kaydı sepsis anından ~3 saat sonra bitiyor; 72. saatte hâlâ kayıtta olanların %83'ü sepsis hastası. Model, alarmlarının %40'ında en büyük gerekçe olarak "yoğun bakımdaki saat"i kullanıyor. Bu yüzden tam kayıt skorları iyimser ([9. rapor](reports/09_kisayol_etkisi.md)).
2. **Yeni hastaneler.** Yerel veri olmadan model, B hastanesinin ilk 48 saatinde SIRS'ten iyi değil. Eşiği yeniden ayarlamak işe yaramıyor; **yaklaşık 5.000 yerel hastayla** ince ayar yarıyor ([11. rapor](reports/11_hastaneye_uyarlama.md)).
3. **Başka hastanede kalibrasyon kayması.** Risk yüzdeleri eğitim hastanelerinde güvenilir, ama B'de riski ~%28 küçümsüyor. Yerel yeniden kalibrasyon (~1.000–5.000 hasta) sayıları düzeltiyor, alarmları düzeltmiyor ([12. rapor](reports/12_kalibrasyon_alt_gruplar.md)).
4. **Erken alarmlar.** Sepsis hastalarının yarısından fazlası sepsisten 12 saatten daha önce alarm alıyor; utility ölçütü bunları yanlış alarm gibi sayıyor.
5. **Kayıt alışkanlığı sinyalleri ve her üniteye tek eşik.** Eksik ünite bilgisi ya da laboratuvar ölçüm sayısı gibi özellikler fizyolojinin yanında kayıt alışkanlıklarını da yansıtıyor. Ünite alanlarını çıkarmak bedelsiz ama alarm yükünü yoğun bakım tipleri arasında dengelemiyor. Yerel veriyle, yanlış alarmı eşitleyecek şekilde seçilen ünite eşikleri dengeliyor; eğitim hastanesinden kopyalanan eşikler ise durumu kötüleştiriyor (B'nin cerrahi YBÜ'sünde %69 yanlış alarm).

## 8. Öneriler

- Sadece tam kayıt utility'sini değil, ilk 48 saat skorlarını ve saat katmanlı AUROC'u da raporlayın.
- Yeni bir hastanede kullanmadan önce: yerel olarak doğrulayın, risk skorunu yeniden kalibre edin, birkaç bin yerel hastayla ince ayar yapın ve ~1.000 yerel hastayla, her yoğun bakım tipinde yanlış alarm oranını eşitleyen eşikler seçin.
- SHAP gerekçelerini hastanın fizyolojisinin değil, modelin bir açıklaması olarak okuyun.

## 9. Etik değerlendirmeler

- Veri kimliksizleştirilmiş ve ODbL lisansıyla açık; bu depoda, aynı lisansla paylaşılan küçük bir türetilmiş demo örneği dışında hasta verisi yok.
- Kalibre edilmemiş ya da kısayola dayanan bir skora fazla güvenmek, sepsisin kaçırılmasına ya da alarm yorgunluğuna yol açabilir. Her iki risk de yukarıda ölçülüp belgelendi.
- Her analiz sabit tohumlarla script'lerden yeniden üretilebilir ve otomatik testlerle kontrol edilir; yukarıdaki her iddia doğrulanabilir.

## 10. Yeniden üretmek

[README.tr.md](README.tr.md#-kurulum) içindeki 31 adımlık analiz hattını çalıştırın. Eğitilmiş modeller depoda yok; açık veriden sabit tohumlarla yeniden üretilir.
