# Erken Sepsis Tahmininde Kayıt Uzunluğu Kısayolu ve Hastane Değişimi: PhysioNet/CinC 2019 Verisi Üzerinde Yeniden Değerlendirme

**Betül ALTUNYUVA**

*Taslak · Aralık 2026* · [English version](SepsisAI_paper.md)

> **Yazara not (göndermeden önce silinecek):** kurum ve iletişim bilgileri boş bırakıldı. Tüm kaynaklar 12 Aralık 2026'da Crossref, PubMed ve arXiv ile karşılaştırıldı (yazarlar, başlık, dergi, yıl, cilt ve sayfalar). Hedefli bir literatür kontrolü ([literature_notes.md](literature_notes.md)) yatış süresi farkının daha önce fark edildiğini [15] ve ICULOS'un bazen sızıntıya karşı önlem olarak çıkarıldığını [16] gösterdi; ancak kesilme mekanizmasının ya da skorlara etkisinin bir tanımı bulunamadı. Yenilik iddiasından önce kapsamlı bir atıf taraması yine de önerilir.

---

## Özet

**Arka plan.** Erken sepsis tahmini modelleri sıklıkla PhysioNet/Computing in Cardiology Challenge 2019 verisinde, tam yoğun bakım kayıtları üzerinden hesaplanan normalize utility skoruyla karşılaştırılır. Bu skorun ne kadarının sepsisi tanımaktan geldiğini ve modellerin yeni bir hastaneye taşınıp taşınmadığını sorduk.

**Yöntem.** İki hastaneden 40.336 yoğun bakım hastasında 194 nedensel saatlik özellikle LightGBM'i, dizi modellerini ve lojistik regresyonu eğittik; yarışmayı kazanan yöntemi yeniden eğittik. Bunları klinik kurallarla (SIRS, qSOFA) hasta düzeyinde bölme, görülmemiş hastane testi, bootstrap güven aralıkları ve tekrarlanan eğitim tohumlarıyla karşılaştırdık. Alarmları SHAP ile açıkladık, değerlendirmeyi her hastanın ilk 48 saatiyle sınırladık ve 250–10.000 yerel hastayla uyarlamayı sınadık.

**Bulgular.** Sepsisli hastaların kayıtları başlangıçtan yaklaşık 3 saat sonra bitiyor, diğer yatışların ise %99,4'ü 60 saatten kısa; bu yüzden 72. saatte hâlâ kaydı süren hastaların %83'ü sepsisli. LightGBM'in alarmlarının %40'ında ana neden yoğun bakımda geçen saatti. Utility'si tam kayıtlardaki 0,451'den (%95 GA 0,414–0,489) ilk 48 saatte 0,234'e (0,174–0,288) düştü (on tohumun ortalaması: 0,439 ve 0,215; SIRS: 0,083 ve 0,008); yarışmayı kazanan yöntem de skorunun yarısını kaybetti. Sabit yoğun bakım saatinde ayırt etme gücü sürdü (AUROC 0,79–0,84). Görülmemiş hastanede ilk 48 saatteki utility on tohumda 0,036 ± 0,030 idi (SIRS: 0,023). Kısayol olmadan eğitilen modeller daha iyi aktarılmadı; 5.000 yerel hastayla ince ayar utility'yi 0,023'ten 0,134 ± 0,007'ye çıkardı. Yerel yeniden kalibrasyon tahmin edilen riskleri düzeltti ama alarmları düzeltmedi. Başlangıçtan 12 saatten daha önce gelen alarmlar yaklaşan sepsisi değil, daha ağır hastaları işaret ediyor gibi göründü.

**Sonuç.** Bu veri setinde tam kayıt utility'si, kayıtların bitiş biçimi nedeniyle performansı abartıyor ve modeller yerel veri olmadan zayıf aktarılıyor. Ufku sınırlanmış değerlendirmeyi, birden çok eğitim tohumunu ve birkaç bin yerel yatışla planlanmış ince ayarı öneriyoruz.

---

## 1. Giriş

Sepsis, enfeksiyona karşı düzensiz konak yanıtının yol açtığı, hayatı tehdit eden organ işlev bozukluğudur [1]. Daha erken tedavi daha düşük ölüm oranıyla ilişkilidir [27]; bu da rutin olarak toplanan yaşamsal bulgulardan ve laboratuvar değerlerinden sepsisi klinik tanıdan saatler önce tahmin eden pek çok modeli motive etmiştir. PhysioNet/Computing in Cardiology Challenge 2019 [2] yaygın kullanılan bir açık kıyaslama sağladı: iki hastanedeki yoğun bakım hastalarının saatlik verisi, Sepsis-3 ile tanımlanan klinik başlangıçtan altı saat önce pozitife dönen bir etiket ve zamanında alarmları ödüllendirip geç ya da yanlış alarmları cezalandıran *normalize utility* skoru.

Klinik makine öğrenmesinde iki kaygı tekrar tekrar karşımıza çıkar. Birincisi, modeller *kısayollar* öğrenebilir: belirli bir veri setinde etiketi klinik mekanizmayla ilgisiz nedenlerle tahmin eden özellikler [3, 4]. İkincisi, bir hastanede doğrulanan modeller başka bir hastanede sıklıkla kötüleşir [4, 5]. Bu çalışma, ikisinin PhysioNet 2019 verisinde erken sepsis tahminini ne kadar etkilediğini ve bunlara karşı ne yapılabileceğini soruyor. Katkılarımız:

1. **Bir kısayol ve nedeni.** Alarm düzeyinde SHAP analizi modellerin kaydın uzunluğuna dayandığını, veri de bunun nedenini gösteriyor: sepsisli kayıtlar başlangıçtan kısa süre sonra bitiyor; yarışma belgeleri bu kesilme biçimini tanımlamıyor.
2. **Raporlanan skorlara etkisi:** klinik kurallar, gradyan artırma, dizi modelleri ve açık kodundan yeniden yazdığımız, yarışmayı kazanan yöntem için ufku sınırlanmış ve zamana göre katmanlanmış değerlendirmeyle ölçüldü.
3. **Yeni bir hastanede neyin işe yarayıp neyin yaramadığı.** Kısayolu öğrenemeyen modeller daha iyi aktarılmıyor; yerel veriyle ince ayar işe yarıyor ve bunun için ne kadar veri gerektiğini ölçüyoruz. Yerel yeniden kalibrasyon olasılıkları düzeltiyor, alarmları düzeltmiyor.
4. **Alarmların ne anlama geldiği:** kimin, ne kadar erken alarm aldığı ve erken bir alarmın yaklaşan sepsisi mi haber verdiği, yoksa daha ağır bir hastayı mı işaret ettiği.
5. **Model gerektirmeyen bir kontrol:** bu tür bir kısayolu herhangi bir saatlik veri setinde işaretliyor ve bir değerlendirme ufku öneriyor; kodla birlikte yayımlandı ve iki açık yoğun bakım veri setinde daha denendi.

### 1.1 İlgili çalışmalar

Bu kıyaslamada yarışmanın en iyi girişleri A ve B hastanelerinin gizli test verisinde 0,40–0,43 utility alırken üçüncü, görülmemiş hastanede sıfırın altına düştü [19]; yani zayıf aktarım iyi biliniyor. Bir yarışma girişi, sepsis olmayan hastaların neredeyse tamamının 60 saat içinde yoğun bakımdan çıktığını, sepsisli hastaların ise daha uzun kaldığını belirtti ve bunu sepsisin komplikasyonlarına bağladı [15]; yakın tarihli bir çalışma ise zamansal sızıntıyı önlemek için ICULOS'u girdilerden çıkarıyor [16]. İkisi de farkın nereden geldiğini açıklamıyor ya da raporlanan skorlara etkisini ölçmüyor. Daha genel olarak, tahmin zamanını sonuca göre seçmek performansı şişirir [17] ve sepsis modelleri sürekli, sabit ufuklu ve en yüksek skor değerlendirmelerinde çok farklı sonuç verir; bunun bir nedeni vaka ve kontrollerin yatış sürelerinin farklı olmasıdır [18]. Sistematik derlemeler de sepsis modellerinin değerlendirilme biçimlerinde büyük farklılıklar bildiriyor [22]. Uluslararası yoğun bakım veri tabanlarında yeni bir merkezin %10'uyla ince ayar dış AUROC'u 0,761'den 0,807'ye çıkardı [20] ve iş birlikli öğrenme veri kıtlığı çeken hastanelere yardımcı oluyor [21]; yarışmanın utility metriğiyle kaç yerel hastanın gerektiği ise bildiğimiz kadarıyla ölçülmedi.

## 2. Veri ve yöntem

### 2.1 Veri

Yarışmanın açık eğitim verisi, A hastanesinden (20.336; %8,8 sepsis) ve B hastanesinden (20.000; %5,7 sepsis) 40.336 yoğun bakım hastasını; 40 değişkenli 1.552.210 saatlik kaydı içerir: 8 yaşamsal bulgu, 26 laboratuvar değeri ve 6 demografik/yatış alanı [2]. `SepsisLabel`, klinik sepsis zamanı *t*<sub>sepsis</sub>'ten altı saat önceden itibaren 1'dir. Saatlerin yalnızca %1,8'i pozitiftir ve herhangi bir saatte laboratuvar değerlerinin %83–99'u eksiktir.

Veri, Amerika Birleşik Devletleri'ndeki iki hastane sisteminin yoğun bakımlarından gelir ve yalnızca A ve B hastaneleri olarak yayımlanmıştır; yarışmanın üçüncü hastanesi açık değildir [2, 19]. Açık eğitim verisindeki tüm hastalar kullanıldı, hiçbiri dışlanmadı. Kayıtlarda takvim tarihi yoktur (zaman yoğun bakıma yatıştan itibaren sayılır), bu nedenle verinin toplandığı dönem bildirilemez; tedaviler de kayıtlı değildir. Etiket, düzenleyiciler tarafından Sepsis-3 ölçütlerinin kayıtlara geriye dönük uygulanmasıyla elde edilmiştir [1, 2]: birbirine belirli bir süre içinde istenen kan kültürü ve antibiyotikle saptanan şüpheli enfeksiyon ve SOFA skorunda en az 2 puanlık akut artış; körleştirilebilecek bir elle değerlendirme içermez. Tablo 1 hastaları tanımlar; iki hastane hasta profili, yoğun bakım türleri ve ölçüm alışkanlıkları bakımından farklıdır (örneğin EtCO2 A hastanesinde hiç kaydedilmez).

**Tablo 1.** Hastanelere göre hastalar. Medyan (çeyrekler arası aralık) ya da yüzde.

| | A hastanesi | B hastanesi | Tümü |
|---|:---:|:---:|:---:|
| Hasta | 20.336 | 20.000 | 40.336 |
| Sepsisli hasta | 1.790 (%8,8) | 1.142 (%5,7) | 2.932 (%7,3) |
| Yaş, yıl | 65 (52–76) | 62 (50–72) | 63 (51–74) |
| Erkek | %58,2 | %53,7 | %55,9 |
| Yoğun bakım türü: dahili / cerrahi / kayıtlı değil | %26,3 / %26,9 / %46,8 | %34,6 / %34,9 / %30,5 | %30,4 / %30,9 / %38,7 |
| Kayıtlı saat | 39 (25–47) | 38 (23–47) | 38 (24–47) |
| İlk pozitif etiketin saati (sepsisli hastalar) | 28 (7–71) | 28 (3–73) | 28 (6–71) |
| Saatlik kayıt | 790.215 | 761.995 | 1.552.210 |
| Pozitif saat | %2,2 | %1,4 | %1,8 |
| Saat başına eksik değer, yaşamsal bulgular (8 değişkende aralık) | %7,7–100 | %12,1–92,4 | %9,9–96,3 |
| Saat başına eksik değer, laboratuvar (26 değişkende aralık) | %85,8–99,9 | %77,8–99,8 | %82,9–99,8 |

### 2.2 Değerlendirme protokolü

- **Bölme.** Hastalar (saatler değil) hastaneye ve sepsis durumuna göre tabakalanarak 70/15/15 oranında eğitim, doğrulama ve test kümelerine ayrıldı: 28.235 / 6.050 / 6.051 hasta; bunların 2.052 / 440 / 440'ı sepsisli.
- **Dış doğrulama.** Modeller ayrıca yalnızca A hastanesinde eğitilip (A'nın eğitim kümesi, 14.235 hasta, 1.253 sepsisli; eşik A'nın doğrulama kümesinde, 3.050 ve 268) A'nın ayrılmış test hastalarında (A → A; 3.051 ve 269) ve B hastanesinin tamamında (A → B; 20.000 ve 1.142) değerlendirildi.
- **Metrik.** Yarışmanın normalize utility'si [2]; vektörel olarak yeniden yazıldı ve referans kodun satır satır aktarımıyla doğrulandı. AUROC ve AUPRC ikincil metrik olarak raporlandı.
- **Eşikler** her zaman doğrulama verisinde seçildi, asla test verisinde seçilmedi.
- **Belirsizlik.** Modeller arasında eşleştirilmiş 1.000 hasta düzeyinde bootstrap yeniden örneklemesinden %95 güven aralıkları; temel deneyler üç rastgele tohumla (42, 7, 123), ana LightGBM ise on tohumla (Bölüm 3.9) tekrarlandı.
- **Çoklu karşılaştırma.** Farklar düzeltilmemiş aralıklarla verildi. Sonradan 128 farklı karşılaştırmanın hepsine, her analizin içinde ve hepsi birden olmak üzere Holm düzeltmesi uygulandı (Ek A.6).
- **Örneklem büyüklüğü.** Mevcut tüm hastalar kullanıldı; önceden örneklem büyüklüğü hesaplanmadı. En küçük test kümesi (A → A için A hastanesininki) 269 sepsisli hasta içerir; ortaya çıkan kesinliği bootstrap aralıklarının genişliği gösterir.

### 2.3 Özellikler ve modeller

LightGBM [6], yalnızca o saate kadar mevcut veriden hesaplanan 194 saatlik özellik kullandı: son gözlenen değerler, ölçüm geçmişi (son ölçümden bu yana geçen saat, ölçüm sayısı ve sıklığı), yaşamsal bulguların altı saatlik eğilimleri, son iki laboratuvar sonucu arasındaki değişim ve klinik skorlar (şok indeksi, SIRS, qSOFA, kısmi bir SOFA skoru ve 24 saatlik artışı). Birim testleri, bir kaydın *t* saatinde kesilmesinin *t* saatindeki özellikleri asla değiştirmediğini ve hastaların birbirini asla etkilemediğini doğruluyor.

Dizi modelleri saat başına 109 ham girdi aldı (GRU-D [7] yaklaşımıyla 34 değişken için son değer, gözlem maskesi ve son ölçümden bu yana geçen sürenin logaritması; artı statik alanlar). GRU [8], 128 birimlik bir girdi gömmesi ve iki tek yönlü katman kullandı; Transformer [9], öğrenilen konumlarla 64 boyutlu gömme, iki kodlayıcı katman, dört başlık ve nedensel dikkat maskesi kullandı. İkisi de ağırlıklı saatlik çapraz entropiyle ve doğrulama AUPRC'sine göre erken durdurmayla eğitildi; testler gelecekteki girdilerin ve dolgunun daha önceki çıktıları asla değiştirmediğini doğruluyor.

LightGBM için eksik değerler doldurulmadı: özellikler her hastanın son gözlenen değerini ileri taşır, son ölçümden bu yana geçen süreyi ve ölçüm sayısını kaydeder; hiç ölçülmemiş değerler eksik bırakılır ve LightGBM bunları kendisi işler. Dizi modelleri aynı ileri taşımayı kullandı, girdileri eğitim kümesinin ortalama ve standart sapmasıyla standartlaştırdı (±5'te kırpılarak), hiç ölçülmemiş değerleri ortalamaya eşitledi ve gözlenenleri maskelerle işaretledi. LightGBM saatlik etiket üzerinde ikili log-kayıpla ve sınıf ağırlıklandırması olmadan eğitildi (öğrenme oranı 0,05, 63 yaprak, yaprak başına en az 200 saat, ağaç başına özelliklerin %70'i ve satırların %80'i, L2 cezası 1, doğrulama ortalama kesinliğiyle erken durdurmalı en fazla 3.000 ağaç); bu ayarlar önceden sabitlendi; sınırlı bir arama daha sonra ayarlamanın sonuçları değiştirip değiştirmeyeceğini sınadı (Ek A.5). Dizi modelleri sepsis saatlerine beş kat ağırlık verdi. Her model saatlik bir risk skoru üretir (LightGBM için bir olasılık); skor, doğrulama verisinde utility'yi en yüksek yapacak biçimde seçilen eşiği aştığında alarm verilir.

Klinik kurallar verideki değişkenlerden oluşturuldu. SIRS; kalp hızı > 90/dk, vücut sıcaklığı > 38 °C ya da < 36 °C, solunum sayısı > 20/dk ya da PaCO2 < 32 mmHg ve lökosit sayısı > 12 ya da < 4 × 10⁹/L ölçütlerini saydı (çomak hücre oranı kayıtlı değil). qSOFA, veride bulunan iki bileşenini kullandı: solunum sayısı ≥ 22/dk ve sistolik kan basıncı ≤ 100 mmHg; bilinç durumu kayıtlı değil. Kısmi SOFA skoru pıhtılaşma, karaciğer, böbrek (yalnızca kreatinin) ve kardiyovasküler (ortalama arter basıncı < 70 mmHg) bileşenlerini kullandı; PaO2, Glasgow Koma Skalası, idrar çıkışı ve vazopresör dozları kayıtlı değil. Skorlar her saat son gözlenen değerlerden hesaplandı ve alarm kesim noktası (örneğin SIRS ≥ 2), modellerin eşikleri gibi doğrulama verisinde seçildi. Bunlar yatak başı taramanın yaklaşık karşılıklarıdır, klinik araçların tam hâlleri değildir.

### 2.4 Açıklama, kısayol analizi ve uyarlama

- **SHAP.** LightGBM için kesin TreeSHAP değerleri [10, 11]; rastgele test saatleri ve her alarm saati için hesaplandı.
- **Ufuk değerlendirmesi.** Her model, her hastanın ilk *H* ∈ {24, 36, 48, 60} saatinde yeniden değerlendirildi; eşik, doğrulama kümesinin aynı ufkunda yeniden ayarlandı.
- **Zamana göre katmanlı AUROC.** Ayırt etme gücü, yoğun bakım süresinin 12 saatlik dilimleri içinde ölçüldü; bu, yatış süresinin etkisini nötrler.
- **Yarışma birincisi.** Kazanan giriş [23] açık kodundan yeniden yazıldı: 276 özellik (ICULOS dahil ham değerler, ICULOS'a bölünmüş ölçüm sayıları, momentler, log-imzalar, kısa pencere uç değerleri) ve gönderilen modelin parametreleriyle, bir alarmın saatlik utility kazancı üzerine eğitilen bir LightGBM regresyon modeli. Ekibin gönderdiği modelle birlikte bizim özelliklerimiz, örnek bir hastada ekibin kaydettiği alarmları 258 saatin 258'inde aynen üretti. O model tüm açık veriyi görmüş olduğu için yöntem bizim bölmelerimizde üç tohumla yeniden eğitildi ve modellerimizle aynı biçimde değerlendirildi.
- **Kayıt uzunluğu kontrolü.** Her hasta için her zaman adımında etiketli bir satır içeren herhangi bir veri seti için model gerektirmeyen bir kontrol (`sepsisai.shortcut_check`). Zaman adımının tek başına pozitif ve negatif satırları ne kadar ayırdığını (her satır kendi zaman adımının etiket oranıyla puanlanır; AUROC), her adımda hâlâ kaydı süren hastalar arasındaki pozitif payının genel paya oranını (zenginleşme) ve pozitif kayıtların ilk pozitif etiketten sonra kaç adım daha sürdüğünü (kuyruk) ölçer. Her ölçü sabit bir eşikte işaretlenir (AUROC ≥ 0,65, zenginleşme ≥ 3×, kuyruğun 90. yüzdeliği ≤ 12 adım); önerilen değerlendirme ufku, zenginleşmenin ilk kez 2×'i aştığı adımdır. Bu örüntüyü içeren ve içermeyen yapay veri setleri test olarak kullanıldı.
- **Kısayolsuz eğitim.** Dört LightGBM sürümü (tam kayıt ya da ilk 48 saat eğitim verisi, zaman özellikleriyle ya da onlarsız), her biri üç tohumla.
- **Hastane uyarlaması.** B hastanesi bir uyarlama havuzuna ve uyarlamada asla kullanılmayan 10.000 hastalık bir test kümesine (ilk 48 saatte sepsis olan 368 hasta) ayrıldı. Havuzdan her boyut için beş tekrarla 250–10.000 hasta çekildi. Stratejiler: uyarlama yok; yalnızca eşiği yeniden ayarlama; ince ayar (A hastanesi modeline öğrenme oranı 0,02 ile 100 ek ağaç, örneğin %70'i kullanılarak, eşik kalan %30'da); yalnızca B hastanesi örneğiyle eğitilmiş bir model; ve yerel ayarlanmış eşikli SIRS.
- **Kalibrasyon.** Beklenen/gözlenen oranı (B/G), genel kalibrasyon (calibration-in-the-large), kalibrasyon eğimi (etiketin tahminin logitine lojistik regresyonu), Brier skoru, 20 eşit sayılı dilimde beklenen kalibrasyon hatası ve güvenilirlik eğrileri [12]; 200 hasta düzeyinde bootstrap yeniden örneklemesiyle. B hastanesinin uyarlama örnekleri ayrıca Platt ölçekleme [13] ve izotonik regresyon [14] için kullanıldı; A hastanesinin olasılık eşiği korundu.
- **Alt gruplar.** Yaş (<45, 45–64, 65–79, ≥80), cinsiyet, yoğun bakım türü (dahili, cerrahi, kayıtlı değil) ve içeride hastane. Hasta düzeyinde bootstrap güven aralıklarıyla tam kayıtlarda utility ve ilk 48 saatte AUROC; en iyi ve en kötü grup arasındaki farklar bağımsız bootstrap yeniden örneklemeleriyle test edildi.
- **Karar eğrileri.** LightGBM'in saatlik olasılığına, her saate, hiçbir saate ve SIRS ≥ 2'ye göre hareket etmenin net faydası [28]; %0,5–20 risk eşiklerinde, her hastanın ilk 48 saatinde (iç test ve B hastanesi), farklar için 200 hasta düzeyinde bootstrap yeniden örneklemesiyle.
- **Ek analizler.** Bölüm 3.6–3.9'da özetlenen analizlerin (birime özgü eşikler, erken alarmlar, hiperparametre ayarı, çoklu karşılaştırma, eğitim tohumları ve kısa eğitim) tanımları ve tam sonuçları Ek A'da. Erken alarm, zamanlama, kısa eğitim ve ters yön analizlerinde plan ve ana karşılaştırmalar, ilgili test hastaları puanlanmadan önce depoya kaydedildi.

## 3. Bulgular

### 3.1 Standart değerlendirme

![Tüm modellerin %95 güven aralıklı utility'si](../reports/figures/readme/tr/results.png)

**Tablo 2.** Tam kayıtlarda normalize utility (%95 GA).

| Model | İç test | A → A | A → B |
|---|:---:|:---:|:---:|
| LightGBM (194 özellik) | **0,451** (0,414–0,489) | **0,422** (0,374–0,468) | 0,262 (0,237–0,290) |
| LightGBM, zaman özellikleri yok | 0,419 (0,378–0,458) | 0,364 (0,319–0,414) | 0,240 (0,215–0,264) |
| Nedensel Transformer | 0,365 (0,324–0,401) | 0,380 (0,329–0,426) | 0,272 (0,245–0,299) |
| GRU | 0,369 (0,328–0,408) | 0,325 (0,269–0,373) | 0,164 (0,137–0,191) |
| Yarışma birincisi, yeniden eğitildi [23] | 0,443 (0,403–0,478) | 0,435 (0,385–0,478) | **0,312** (0,288–0,337) |
| Lojistik regresyon | 0,322 | 0,357 | 0,238 |
| SIRS | 0,083 | 0,053 | −0,014 |
| qSOFA (3 bileşenden 2'si) | 0,018 | 0,018 | −0,180 |

LightGBM aynı hastanelerde en iyisiydi (iç AUROC 0,852). B hastanesinde tek bir çalıştırma Transformer'ın daha iyi genelleştiğini düşündürdü (0,272'ye karşı 0,262), ancak eşleştirilmiş bootstrap farkı sıfırdan ayırt edilemedi (+0,010, GA −0,007 ile +0,026) ve üç tohumun ortalaması ikisi için de 0,268 oldu. Transformer tohumlar arasında daha kararlıydı (SS 0,005'e karşı 0,013). Tablo 2 ve 3, önceden sabitlenen 42 tohumuyla eğitilmiş tekil modelleri gösteriyor; bu tohum iç test kümesinde LightGBM için elverişli çıktı; on tohumun ortalamaları Bölüm 3.9'da.

### 3.2 Bir kayıt uzunluğu kısayolu

İç test kümesinde tam modelin alarmlarının %40'ında en büyük tekil SHAP katkısı "yoğun bakımdaki saat" idi ve alarmların %45'ini yatışla ilgili özellikler yönlendirdi. Zaman özelliklerini çıkarmak yalnızca 0,033 utility kaybettirdi; bu da söz konusu bağımlılığı gizlemişti.

![Hâlâ kaydı süren hastalar arasında sepsis oranı](../reports/figures/readme/tr/shortcut.png)

Neden, kayıtların bitiş biçiminde. Sepsisli hastaların kayıtları *t*<sub>sepsis</sub>'ten en fazla yaklaşık üç saat sonra bitiyor (%64'ünde tam üç saat, %27'sinde iki saat); bu da utility penceresinin kapandığı nokta. Buna karşın sepsis olmayan yatışların %99,4'ü 60 saatten kısa. Sonuç olarak hâlâ kaydı süren hastalar arasında sepsisli olanların payı genelde %7,3'ten 72. saatte %83'e (1.030 hasta) çıkıyor. Nedensel bir model kaydın ne zaman biteceğini göremez, dolayısıyla bu bir sızıntı değil; ama "hâlâ yoğun bakımda olmak" burada gerçek bir yoğun bakımda taşımayacağı bir bilgi taşıyor. Yatış süresi farkının kendisi yarışma sırasında fark edilmiş ve klinik bir etki olarak yorumlanmıştı [15]. Düzenleyicilerin belgeleri yalnızca yoğun bakımdan çıkışta ve iki haftada kesilmeyi tanımlıyor [2, 19]; sepsisli kayıtların utility penceresinin kapandığı noktada bittiğine dair bir tanıma rastlamadık.

Model gerektirmeyen kontrol bu örüntüyü hiçbir model olmadan, iki hastanede de ve üç ölçünün hepsinde buluyor: yoğun bakım saati tek başına saatlik etiketleri AUROC 0,70 ile ayırıyor, zenginleşme 11,5×'e ulaşıyor ve sepsisli kayıtların %90'ı ilk pozitif etiketten sonraki 9 saat içinde (yani başlangıçtan yaklaşık 3 saat sonra) bitiyor. Olağan sağlama yöntemi olan medyan yatış süresi bunu kaçırırdı (sepsisli hastalarda 38, sepsis olmayanlarda 39 saat). Kontrol ilk 49 saatin değerlendirilmesini öneriyor; bu, burada incelemeyle seçilen 48 saate çok yakın. İlk 48 saatte yalnızca zamana dayalı AUROC 0,57'ye düşüyor ve yalnızca kuyruk işareti kalıyor.

Kontrol iki başka açık yoğun bakım veri setinde de beklendiği gibi davrandı (Ek A.1). Her kaydın tasarım gereği 48 saatte kesildiği PhysioNet/CinC 2012 verisinde [24] ve eICU demo verisinde [25] ölüm ya da kötüleşme [26] için hiçbir şey bulmadı. Sepsis-3 benzeri bir etiketle eICU demo verisi daha zayıf bir örüntü gösterdi (üç işaretten biri; çapraz uydurulmuş yalnızca zamana dayalı AUROC 0,63), çünkü sepsisli hastalar daha uzun kalıyor. Ancak bu hastaların kayıtları ilk pozitif etiketten sonra medyan 64 saat daha sürdü; PhysioNet 2019'da ise 9 saat. Sepsisli hastaların daha uzun kalması klinik bir etkidir; başlangıçtan birkaç saat sonra duran kayıtlar ise değildir. Dolayısıyla PhysioNet 2019'daki kısayolun gücü, kayıtlarının hazırlanma biçimini yansıtıyor.

### 3.3 Kısayolun etkisi

![Değerlendirilen ufka göre utility](../reports/figures/readme/tr/truncation_horizon.png)

**Tablo 3.** Her hastanın ilk 48 saatinde utility (%95 GA).

| Model | İç test | A → B |
|---|:---:|:---:|
| LightGBM | 0,234 (0,174–0,288) | 0,012 (−0,017–0,042) |
| LightGBM, zaman özellikleri yok | 0,212 (0,141–0,269) | 0,049 (0,020–0,076) |
| GRU | 0,162 (0,105–0,215) | −0,027 (−0,056–0,002) |
| Nedensel Transformer | 0,102 (0,049–0,147) | 0,024 (−0,006–0,051) |
| Yarışma birincisi, yeniden eğitildi [23] | 0,224 (0,166–0,275) | **0,083** (0,054–0,110) |
| SIRS | 0,008 (−0,005–0,023) | 0,023 (0,014–0,035) |

İlk 48 saatle sınırlandığında LightGBM'in iç utility'si 0,451'den 0,234'e düştü. Bu şişmenin bir kısmı modelden değil, değerlendirilen popülasyondan geliyor: hiç zaman bilgisi kullanmayan SIRS de 0,008'den (ilk 48 saat) 0,083'e (tam kayıt) yükseldi, çünkü 60. saatten sonra neredeyse her alarm sepsisli bir hastaya denk geliyor. B hastanesinde LightGBM ilk 48 saatte SIRS'ten ayırt edilemedi (fark −0,012, GA −0,041 ile +0,018); tam kayıttaki 0,262'lik skorunun neredeyse tamamı 60. saatten sonra geldi (ilk 60 saatte 0,047).

Fizyolojik sinyalin kendisi gerçekti. İlk 48 saatin 12 saatlik yoğun bakım dilimleri içinde LightGBM'in iç test AUROC'u 0,79–0,84 idi; yalnızca saati bilen bir skor ise 0,48–0,56'ya ulaştı. Zorluk, utility'nin ödüllendirdiği *zamanlamada*, özellikle yatıştan kısa süre sonra sepsis gelişen hastalarda.

**Yarışmayı kazanan yöntem de aynı davranıyor.** Kazanan ekibin gönderdiği modelde [23] ICULOS toplam bölünme kazancının %30,4'ünü taşıyordu; bu, ikinci özelliğin dokuz katı. Bizim bölmelerimizde yeniden eğitildiğinde (Tablo 2 ve 3; değerler tohum 42 için) aynı hastanelerde LightGBM'imizle eşit çıktı (iç testin ilk 48 saatinde fark −0,010, GA −0,042 ile +0,021) ve yalnızca ilk 48 saat değerlendirildiğinde skorunun benzer bir payını kaybetti: içeride 0,443 → 0,224, B hastanesinde 0,312 → 0,085 (üç tohumun ortalaması). Tam kayıtlarda alarmlarının %57'sinde en büyük SHAP nedeni yoğun bakımdaki saatti (LightGBM'imizde %40). Ancak B hastanesinin ilk 48 saatinde modellerimizden açıkça daha fazla sinyal korudu (üç tohumda 0,085 ± 0,003; LightGBM'imize göre +0,070, GA +0,050 ile +0,091, SIRS'e göre +0,059); bu fark en çok ilk 12 saatte (AUROC 0,65'e karşı 0,59). Yine de bu, kendi hastanesindeki skorunun (0,197) ve yerel ince ayarın (Bölüm 3.5) çok altında.

![Değerlendirilen ufka göre yarışma birincisi](../reports/figures/challenge_winner.png)

### 3.4 Kısayol olmadan eğitim

![Kısayolsuz eğitim](../reports/figures/readme/tr/shortcut_free.png)

**Tablo 4.** İlk 48 saatte utility, üç tohumda ortalama ± SS.

| Sürüm | İç test | A → A | A → B |
|---|:---:|:---:|:---:|
| Tam kayıt, tüm özellikler | 0,220 ± 0,012 | 0,172 ± 0,009 | 0,027 ± 0,024 |
| Tam kayıt, zaman özellikleri yok | 0,202 ± 0,014 | 0,149 ± 0,012 | 0,036 ± 0,016 |
| Yalnızca ilk 48 sa | 0,216 ± 0,016 | 0,149 ± 0,004 | 0,020 ± 0,010 |
| Yalnızca ilk 48 sa, zaman özellikleri yok | 0,201 ± 0,005 | 0,149 ± 0,015 | 0,009 ± 0,010 |
| SIRS | 0,008 | 0,001 | 0,023 |

Yalnızca ilk 48 saatte eğitmek kısayolu öğrenme fırsatını ortadan kaldırıyor ve içeride neredeyse hiçbir şey kaybettirmiyor (0,216'ya karşı 0,220); zaman özelliklerinin SHAP payını da %9,1'den %6,7'ye düşürdü. Aktarımı ise **iyileştirmedi**: B hastanesinde tüm sürümler klinik kural düzeyinde kaldı ve farklar tohumdan tohuma değişimden büyük değildi.

Tek tohumlu iki sonuç tekrarlamada ayakta kalmadı. 42 tohumuyla, zaman özellikleri olmayan model B hastanesinde tam modelden anlamlı olarak daha iyi göründü (+0,037, GA +0,022 ile +0,053), ilk 48 saat eğitimi de anlamlı olarak daha iyi göründü (+0,020, GA +0,003 ile +0,036); üç tohumun ortalamasında iki fark da tutarlı değildi. İlki, tüm karşılaştırmalar üzerinden yapılan düzeltmeden bile geçti (Ek A.6); yani düzeltme bunu yakalayamazdı. Hasta düzeyinde bootstrap aralıkları test kümesi değişkenliğini yakalar, eğitim rastlantısallığını yakalamaz.

### 3.5 Hastane uyarlaması

![Hastane uyarlaması](../reports/figures/readme/tr/adaptation.png)

**Tablo 5.** B hastanesinin ayrılmış test kümesinde (ilk 48 saat) utility, beş tekrarda ortalama ± SS.

| Kullanılan B hastanesi hastası | 250 | 1.000 | 2.500 | 5.000 | 10.000 |
|---|:---:|:---:|:---:|:---:|:---:|
| Örnekteki sepsisli hasta (ortalama) | 10 | 37 | 94 | 190 | 375 |
| Uyarlama yok | 0,023 | 0,023 | 0,023 | 0,023 | 0,023 |
| Yalnızca eşiği yeniden ayarlama | 0,011 ± 0,015 | 0,014 ± 0,009 | 0,018 ± 0,011 | 0,022 ± 0,001 | 0,021 ± 0,000 |
| **İnce ayar** | 0,025 ± 0,062 | 0,075 ± 0,041 | 0,068 ± 0,047 | **0,134 ± 0,007** | **0,173 ± 0,020** |
| Yalnızca B hastanesi modeli | −0,017 ± 0,045 | 0,019 ± 0,053 | 0,053 ± 0,029 | 0,112 ± 0,018 | 0,139 ± 0,021 |
| SIRS, yerel eşik | 0,008 ± 0,009 | 0,008 ± 0,009 | 0,011 ± 0,008 | 0,015 ± 0,000 | 0,015 ± 0,000 |

Yalnızca eşiği yeniden ayarlamanın hiçbir örnek boyutunda etkisi olmadı; A hastanesi modelinin B hastanesindeki AUROC'u (0,709) sorunun çalışma noktasında değil sıralamada olduğunu gösteriyor. İnce ayar 5.000 hastadan (yaklaşık 190 sepsisli) itibaren tutarlı hale geldi ve 10.000 hastayla 0,173'e ulaştı; bu, aynı modelin kendi hastanesindeki skorunun (0,149) üzerinde. İlk tekrarda uyarlama yokluğuna göre kazanç +0,132 idi (GA +0,094 ile +0,169). Her boyutta yalnızca B hastanesi verisiyle eğitilmiş modeli geride bıraktı (10.000'de 0,173'e karşı 0,139; fark −0,047, GA −0,077 ile −0,015; bu analiz içindeki düzeltmeden sonra anlamlı, tüm karşılaştırmalar üzerinden değil). Yaklaşık 2.500 hastanın altında kazanç tekrarlar arasında çok değişti (SS 0,04–0,06), oysa AUROC 250 hastayla bile 0,709'dan 0,742'ye yükseldi. Olası darboğaz, bir avuç sepsisli hastadan eşik seçmek.

### 3.6 Kalibrasyon ve alt gruplar

![Kalibrasyon eğrileri](../reports/figures/readme/tr/calibration.png)

**Tablo 6.** Ana LightGBM modelinin her hastanın ilk 48 saatindeki kalibrasyonu (%95 GA).

| Test kümesi | B/G | Genel kalibrasyon | Eğim | AUROC |
|---|:---:|:---:|:---:|:---:|
| İç test | 0,98 (0,88–1,12) | 0,02 (−0,11–0,14) | 1,05 (0,98–1,13) | 0,815 |
| A → A | 0,83 (0,72–1,00) | 0,19 (0,00–0,35) | 0,83 (0,73–0,93) | 0,773 |
| A → B | 0,72 (0,67–0,79) | 0,34 (0,25–0,41) | 0,66 (0,60–0,73) | 0,683 |

Model iç test kümesinde iyi kalibre idi: tahmini riski yaklaşık %5 olan saatlerde pozitif etiket oranı da yaklaşık %5'ti. B hastanesinde riski yaklaşık %28 düşük tahmin etti ve tahminleri fazla uçtaydı. Kısayol kalibrasyonu da etkiledi: B hastanesinin tam kayıtlarında aynı model riski *yüksek* tahmin etti (B/G 1,25, GA 1,13–1,39); yani hatanın yönü hangi saatlerin değerlendirildiğine bağlıydı. İlk 48 saat modeli ilk 48 saatte benzer davrandı (B'de B/G 0,74, eğim 0,73) ve tam kayıtlarda riski düşük tahmin etti (B/G 0,55–0,73); geç ve çoğunlukla sepsisli saatleri hiç görmemiş bir modelden beklenen de buydu.

A hastanesinin ilk 48 saat modelini B hastanesi hastalarıyla (Bölüm 3.5'teki örneklerin aynısı) yeniden kalibre etmek olasılıklarını düzeltti: 5.000 hastayla Platt ölçekleme B/G 1,04 ± 0,06 ve eğim 1,02 ± 0,06 verdi; 250 hasta ise kararsız sonuç verdi (B/G SS 0,40). A hastanesinin olasılık eşiği korunduğunda utility iyileşmedi (0,021 ± 0,002; uyarlama olmadan 0,023; izotonik regresyon 0,012 ± 0,012). Eşik, olasılıklar yanlış olduğu için değil, model B hastanesi hastalarını kötü sıraladığı için aktarılamıyor.

İç test kümesinde yaşa ya da cinsiyete göre hiçbir fark anlamlı değildi. B hastanesinde dahili yoğun bakım hastaları 0,178, yoğun bakım birimi kayıtlı olmayan hastalar 0,312 aldı (fark 0,134, GA 0,069 ile 0,199); AUROC neredeyse aynıydı (0,688'e karşı 0,675). Fark yanlış alarmlardan geldi: sepsis olmayan hastaların %46'sına karşı %20'sinde alarm vardı. Yoğun bakım birimi alanları olmadan yeniden eğitmek farkı kapatmadı. En az 1.000 yerel hastada seçilen, yanlış alarm oranını eşitleyen birime özgü eşikler, birimler arasındaki yanlış alarm farkını utility'yi düşürmeden 24 yüzde puanından 3'e indirdi; ancak dahili yoğun bakımda sepsis yine daha az zamanında yakalandı (%58'e karşı %64 ve %72). Ayrıntılar Ek A.2'de.

### 3.7 Alarm yükü ve erken alarmlar

Tam kayıtlarda utility'yi en yükseğe çıkaran eşikte LightGBM, sepsisli hastaların %82'si için ideal pencerede (başlangıçtan 12 saat önce ile 3 saat sonra arası) alarm verdi; ancak sepsis olmayan hastaların %30'u en az bir yanlış alarm aldı ve sepsisli hastaların %57'si ilk alarmını başlangıçtan 12 saatten daha önce aldı. Riskin son üç saatte ortalamasını almak, hasta-günü başına yeni alarmları %29 azalttı (0,47'den 0,33'e); utility ise neredeyse değişmedi (0,450).

Ardından başlangıçtan 12 saatten daha önce gelen alarmların ne anlama geldiğini sorduk (Ek A.3). Yoğun bakımın ilk 48 saatinde, ileride sepsis gelişen hastalar aynı yoğun bakım saatindeki hiç sepsis gelişmeyen hastalardan 3,47 kat (GA 3,01–3,99), yeni hastanede 2,35 kat (2,11–2,64) daha sık alarmdaydı. Oran başlangıç yaklaştıkça büyümedi (iç test: başlangıçtan 12–24 saat önce 3,6; 48 saatten daha önce 3,3). Yani erken alarmlar yaklaşan olayı değil, daha ağır hastaları işaret ediyor gibi görünüyor. 48 saat sınırı, bütün saatler için planlanan karşılaştırmanın (1,56 ve 1,09) kısayolla seyreldiği görüldükten sonra eklendi. Denediğimiz alarm kurallarının hiçbiri bu tabloyu değiştirmedi. Yalnızca başlangıçtan önceki son 12 saati daha önceki saatlerden ayırmak için eğitilen bir model, aynı yoğun bakım saatinde ancak 0,60 AUROC değerine ulaştı (GA 0,56–0,64; yeni hastane 0,57); yalnızca yatış bilgilerini gören kontrol 0,56 aldı. Demek ki kayıtlar sepsisin ne zaman başlayacağına dair az bilgi içeriyor gibi görünüyor.

### 3.8 Karar eğrileri

Her hastanın ilk 48 saatinde modelin riskine göre hareket etmek, her saatte ya da hiçbir saatte alarm vermekten iç test kümesinde %0,5–7,5, B hastanesinde ise yalnızca %0,75–4 risk eşiklerinde daha yüksek net fayda sağladı (Ek A.4). Model, iki test kümesinde de %2'den itibaren her eşikte SIRS ≥ 2'den üstündü. Geriye dönük veride net fayda, doğru ve yanlış alarmlar arasındaki dengeyi tanımlar; hastaların yarar göreceğini göstermez, bunun için ileriye dönük bir değerlendirme gerekir.

### 3.9 Bulguların sağlamlığı

- **Eğitim tohumları (Ek A.7).** Ana modelin tohumu, on tohum içinde en yüksek iç utility'yi verdi: tam kayıtlarda ortalama 0,439 ± 0,008'e karşı 0,451, ilk 48 saatte 0,215 ± 0,012'ye karşı 0,234. B hastanesinin ilk 48 saatinde ise zayıf modeller arasındaydı (0,036 ± 0,030'a karşı 0,012; aralık −0,003 ile 0,070). Yöntemi ortalamalar daha iyi özetliyor ve iki ana bulgu onlar için de geçerli: skor ilk 48 saatte yarıya iniyor, aktarım zayıf kalıyor. On modelin topluluğu, ortalama tek modelden biraz daha iyiydi.
- **Hiperparametre ayarı (Ek A.5).** 16 ayar üzerinde rastgele arama ana modeli iyileştirmedi; her ayar aynı yarıya inmeyi ve B hastanesine olan aynı farkı gösterdi. Değişmemiş tek bir ayarı yeniden eğitmek iç utility'yi 0,044 düşürdü; bu yüzden tek eğitim koşuları arasındaki 0,02–0,04 düzeyindeki farklar fazla yorumlanmamalı.
- **Çoklu karşılaştırma (Ek A.6).** Aralığı sıfırı dışlayan 71 farktan 46'sı kendi analizi içinde, 40'ı ise 128 karşılaştırmanın tümü üzerinden yapılan Holm düzeltmesinden sonra anlamlı kaldı. Ana bulgular ikisinde de ayakta kaldı.
- **Kısa eğitim (Ek A.8 ve A.9).** B hastanesinde uzun eğitim daha zayıf aktarımla birlikte görüldü. Yalnızca A hastanesinde, bir standart hata kuralıyla [29] kısaltılan modeller A'dan B'ye daha iyi aktarıldı (0,036'ya karşı 0,073, on tohumun ortalaması), ama aynı kural B'den A'ya başarısız oldu (0,043'e karşı 0,006). Bu yüzden önermiyoruz. Aktarım iki yönde de zayıftı.

## 4. Tartışma

**Bu veri setinde tam kayıt utility'si iyimser.** Kayıt uzunluğu artefaktı, yoğun bakımda geçen süreyle ilişkili her sinyali ödüllendiriyor; zamandan habersiz bir kural bile geç ve çoğunlukla sepsisli popülasyondan yararlanıyor. Dolayısıyla bu veri üzerindeki karşılaştırmalar ufku sınırlanmış utility'yi ve zamana göre katmanlanmış ayırt etme gücünü de raporlamalı. Bu, bilinen bir sorunun bu kıyaslamaya özgü bir örneği: tahmin zamanı sonuca bağlı olduğunda performans abartılır [17] ve vaka ile kontroller arasındaki yatış süresi farkları değerlendirmeyi bozar [18]. Yarışmayı kazanan yöntem de aynı kısayola dayanıyor; dolayısıyla yarışmanın A ve B hastanelerindeki gizli test skorları (0,43) da onu içeriyor. Böyle bir bağımlılığı fark etmek için toplu ablasyonlar yetmiyor: zaman özelliklerini çıkarmak utility'yi yalnızca 0,03 değiştirdi, alarm başına açıklamalar ise alarmların %40'ının ona dayandığını gösterdi.

**Hastane değişimi daha büyük sorun ve kısayoldan kaynaklanmıyor.** Kısayolu öğrenemeyen modeller daha iyi aktarılmadı. İki hastane hasta karışımı ve ölçüm pratiği bakımından farklı (örneğin EtCO2 A hastanesinde hiç kaydedilmiyor) ve A hastanesi modelinin B hastanesi hastalarını sıralaması zayıf. Yerel kalibrasyonun en ucuz biçimi olan eşiği yeniden ayarlamak bir sıralama sorununu çözemez. Kazanan yöntemin tasarımı (saatlik utility kazancı üzerine regresyon, örnekleme hızı ve moment özellikleri, yol imzaları) B hastanesinde modellerimizden daha fazla erken sinyal korudu; bu seçimlerden hangisinin aktarıma yardım ettiği henüz test edilmedi. Yarışmanın kendisi de gizli üçüncü hastanede aynı tabloyu gösterdi [19].

**Kalibrasyon ve aktarım farklı sorunlar.** Bir model kendi hastanesinde iyi kalibre, yeni bir hastanede kötü kalibre olabilir; kayıt uzunluğu artefaktı hatanın yönünü bile tersine çevirebilir. Yerel yeniden kalibrasyon ucuzdur (iki parametre) ve yaklaşık 1.000–5.000 yerel hastayla gösterilen risk yüzdelerini anlamlı kılar, ama sıralamayı, dolayısıyla alarm utility'sini değiştirmez. Alt grup sonuçları da aynı yönü gösteriyor: B hastanesindeki en büyük fark, yoğun bakım türüne bağlı yanlış alarmlarla açıklandı ve birim alanlarını çıkarmak bunu çözmedi. Yaklaşık 1.000 yerel hastada seçilen, yanlış alarm oranını eşitleyen birime özgü eşikler, utility'den ödün vermeden alarm yükünü dengeledi; zamanında yakalamadaki kalan fark model tarafında çalışma gerektiriyor.

**Yerel ince ayar etkili ama veri gerektiriyor.** A hastanesi modelinden başlamak, her örnek boyutunda sıfırdan yerel eğitimden daha iyiydi ve birkaç bin yerel yatış, özgün hastanenin performansını aşmaya yetti. Daha az hastayla sonuç güvenilmezdi; bunun başlıca nedeni çalışma noktası seçmek için yeterli sepsis vakası bulunmaması. Bu, yeni bir merkezin küçük bir payıyla ince ayarın kaybedilen ayırt etme gücünün büyük kısmını geri kazandırdığı çok merkezli çalışmalarla uyumlu [20, 21]; bizim katkımız, yarışmanın kendi utility metriğiyle örnek boyutu eğrisi.

**Erken alarm bir geri sayım değil.** Sepsisli hastaların yarısından fazlası ilk alarmını başlangıçtan 12 saatten daha önce aldı; bu, çok erken bir yakalama gibi okunabilir. Karşılaştırmamız aksini düşündürüyor: bu alarmlar daha ağır hastalara denk geliyor gibi görünüyor, başlangıç yaklaştıkça sıklaşmıyor ve kaydedilen değişkenler sepsisin ne zaman başlayacağı hakkında az şey söylüyor. Bu veride bir alarmı "yüksek risk" diye okumak savunulabilir, "saatler içinde sepsis" diye okumak savunulamaz. Başlangıç zamanını tahmin etmek büyük olasılıkla bu veri setinde olmayan tedavi, kültür ya da klinik not gibi bilgiler gerektiriyor.

**Yöntemsel dersler.** Tek bir eğitim tohumundan hesaplanan hasta düzeyinde aralıklar, tohumlar arasında tekrarlanmayan iki "anlamlı" fark üretti; bunlardan biri katı bir çoklu karşılaştırma düzeltmesinden de geçerdi. Zayıf aktarım için A'dan B'ye on tohumda ikna edici görünen bir çözüm, B'den A'ya başarısız oldu (Ek A.8 ve A.9). Ne dar bir aralık ne de düzeltilmiş bir p değeri, sonucun başka bir eğitim koşusuna ya da başka bir hastane çiftine taşındığını gösterir. Test kümesi belirsizliğinin yanında eğitim tohumu değişkenliğini raporlamak gradyan artırmalı modeller için ucuzdur ve rutin olmalıdır.

**Sınırlılıklar.** Yalnızca iki hastane vardı; yarışmanın gizli üçüncü hastanesi açık değil ve uyarlama tek bir yeni hastanede test edildi. Etiketler Sepsis-3 ölçütlerinin geriye dönük uygulanmasından geliyor. Klinik kurallar kısmi (bilinç durumu olmadan qSOFA; solunum ve nörolojik bileşenleri olmadan SOFA) ve antibiyotik, sıvı ya da vazopresör gibi tedaviler kayıtlı değil; bu yüzden ne modeller ne de kurallar verilmiş tedaviyi hesaba katabiliyor. Veride etnik köken ya da sosyoekonomik alan yok; bu yüzden adalet analizi yaş, cinsiyet ve yoğun bakım türüyle sınırlı kaldı. Çoklu karşılaştırma düzeltmesi analizlerden sonra eklendi, grupları da sonradan tanımlandı; karar eğrisi aralıkları ise her eşik için ayrı ayrı, düzeltme yapılmadan okundu. Hiperparametreler yalnızca 16 ayarlık sınırlı bir aramada, her ayar bir kez eğitilerek ayarlandı, ince ayar ayarları sabitti, ilk 48 saatteki erken alarm karşılaştırması planlanan sürümü görüldükten sonra eklendi ve ileriye dönük ya da klinik bir değerlendirme yapılmadı. Modeller yalnızca araştırma amaçlıdır ve klinik kararlarda kullanılmamalıdır.

## 5. Sonuç

PhysioNet/CinC 2019 verisinde güçlü bir gradyan artırmalı model klinik kuralları açıkça geride bırakıyor; ancak standart tam kayıt değerlendirmesi, kayıtların kesilme biçimi nedeniyle performansını abartıyor ve model görülmemiş bir hastaneye zayıf aktarılıyor. Yarışmayı kazanan yöntem de kayıt uzunluğuna aynı biçimde dayanıyor. Kısayolu kaldırmak aktarımı çözmüyor; birkaç bin yerel yoğun bakım yatışıyla ince ayar çözüyor. Erken alarmlar başlangıç zamanını değil, daha ağır hastaları gösteriyor. Bu kıyaslama üzerinde geliştirilen modellere ufku sınırlanmış değerlendirme, zamana göre katmanlanmış ayırt etme gücü, alarm düzeyinde açıklamalar, çok tohumlu raporlama ve açık bir yerel uyarlama planı eşlik etmeli; yayımlanan kayıt uzunluğu kontrolü de başka saatlik veri setlerinde, model eğitilmeden önce çalıştırılabilir.

## Kod ve veri erişilebilirliği

Tüm kod, testler ve raporlar proje deposunda (script'ler `01`–`45`, sırayla çalıştırılır; kayıt uzunluğu kontrolü `python -m sepsisai.shortcut_check` ile çalışır). Veri, PhysioNet'ten Open Data Commons Open Database License altında açık olarak erişilebilir [2].

## Etik beyanı

Bu çalışmada yalnızca açık erişimli ve kimliksizleştirilmiş PhysioNet/CinC 2019 yarışma verisi [2] kullanıldı. Yeni veri toplanmadı ve hiçbir hastayla iletişime geçilmedi; bu nedenle etik kurul onayı ya da aydınlatılmış onam gerekmedi.

## Protokol, kayıt ve hasta katılımı

Önceden bir çalışma protokolü hazırlanmadı ve çalışma kayıt altına alınmadı; analiz kararları, alındıkları sırayla depodaki proje günlüğünde kayıtlıdır; sonradan yapılan dört analizin (Ek A.3, A.8 ve A.9) planı ise test hastaları puanlanmadan önce oraya kaydedildi. Hastalar ve kamu, çalışmanın tasarımına, yürütülmesine ya da raporlanmasına katılmadı.

## Finansman ve çıkar çatışması

Bu çalışma bağımsız, kişisel bir proje olarak yürütüldü ve özel bir finansman almadı. Yazar herhangi bir çıkar çatışması olmadığını beyan eder.

## Kaynaklar

1. Singer M, Deutschman CS, Seymour CW, et al. The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). *JAMA*. 2016;315(8):801–810.
2. Reyna MA, Josef CS, Jeter R, Shashikumar SP, Westover MB, Nemati S, Clifford GD, Sharma A. Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine*. 2020;48(2):210–217.
3. Geirhos R, Jacobsen JH, Michaelis C, et al. Shortcut learning in deep neural networks. *Nature Machine Intelligence*. 2020;2:665–673.
4. Zech JR, Badgeley MA, Liu M, Costa AB, Titano JJ, Oermann EK. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: a cross-sectional study. *PLOS Medicine*. 2018;15(11):e1002683.
5. Wong A, Otles E, Donnelly JP, et al. External Validation of a Widely Implemented Proprietary Sepsis Prediction Model in Hospitalized Patients. *JAMA Internal Medicine*. 2021;181(8):1065–1070.
6. Ke G, Meng Q, Finley T, et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *Advances in Neural Information Processing Systems* 30. 2017.
7. Che Z, Purushotham S, Cho K, Sontag D, Liu Y. Recurrent Neural Networks for Multivariate Time Series with Missing Values. *Scientific Reports*. 2018;8:6085.
8. Cho K, van Merriënboer B, Gulcehre C, et al. Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation. *Proceedings of EMNLP*. 2014.
9. Vaswani A, Shazeer N, Parmar N, et al. Attention Is All You Need. *Advances in Neural Information Processing Systems* 30. 2017.
10. Lundberg SM, Lee SI. A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems* 30. 2017.
11. Lundberg SM, Erion G, Chen H, et al. From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*. 2020;2:56–67.
12. Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles heel of predictive analytics. *BMC Medicine*. 2019;17:230.
13. Platt J. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In: *Advances in Large Margin Classifiers*. MIT Press; 1999.
14. Zadrozny B, Elkan C. Transforming classifier scores into accurate multiclass probability estimates. *Proceedings of KDD*. 2002.
15. Singh J, Oshiro K, Krishnan R, Sato M, Ohkuma T, Kato N. Utilizing Informative Missingness for Early Prediction of Sepsis. *Computing in Cardiology* 2019;46. doi:10.22489/CinC.2019.280
16. Jin H, Lee H. Leakage-Aware Federated Learning for ICU Sepsis Early Warning: Fixed Alert-Rate Evaluation on PhysioNet/CinC 2019 and MIMIC-IV. *Applied Sciences*. 2026;16(6):2735. doi:10.3390/app16062735
17. Sherman E, Gurm H, Balis U, Owens S, Wiens J. Leveraging Clinical Time-Series Data for Prediction: A Cautionary Tale. *AMIA Annual Symposium Proceedings*. 2017;2017:1571–1580.
18. Do DK, Rockenschaub P, Boie SD, Kumpf O, Volk HD, Balzer F, von Dincklage F, Lichtner G. The Impact of Evaluation Strategy on Sepsis Prediction Model Performance Metrics in Intensive Care Data: Retrospective Cohort Study. *Journal of Medical Internet Research*. 2026;28:e72083. doi:10.2196/72083
19. Reyna MA, Clifford GD. Voting of predictive models for clinical outcomes: consensus of algorithms for the early prediction of sepsis from clinical data and an analysis of the PhysioNet/Computing in Cardiology Challenge 2019. arXiv:2012.11013. 2020.
20. Moor M, Bennett N, Plečko D, Horn M, Rieck B, Meinshausen N, Bühlmann P, Borgwardt K. Predicting sepsis using deep learning across international sites: a retrospective development and validation study. *eClinicalMedicine*. 2023;62:102124. doi:10.1016/j.eclinm.2023.102124
21. Ding R, Rong F, Han X, Wang L. Cross-center Early Sepsis Recognition by Medical Knowledge Guided Collaborative Learning for Data-scarce Hospitals. *Proceedings of the ACM Web Conference (WWW '23)*. 2023. doi:10.1145/3543507.3583989
22. Moor M, Rieck B, Horn M, Jutzeler CR, Borgwardt K. Early Prediction of Sepsis in the ICU Using Machine Learning: A Systematic Review. *Frontiers in Medicine*. 2021;8:607952.
23. Morrill J, Kormilitzin A, Nevado-Holgado A, Swaminathan S, Howison S, Lyons T. The Signature-Based Model for Early Detection of Sepsis From Electronic Health Records in the Intensive Care Unit. *Computing in Cardiology*. 2019;46. doi:10.22489/CinC.2019.014
24. Silva I, Moody G, Scott DJ, Celi LA, Mark RG. Predicting in-hospital mortality of ICU patients: the PhysioNet/Computing in Cardiology Challenge 2012. *Computing in Cardiology*. 2012;39:245–248.
25. Pollard TJ, Johnson AEW, Raffa JD, Celi LA, Mark RG, Badawi O. The eICU Collaborative Research Database, a freely available multi-center database for critical care research. *Scientific Data*. 2018;5:180178.
26. Harutyunyan H, Khachatrian H, Kale DC, Ver Steeg G, Galstyan A. Multitask learning and benchmarking with clinical time series data. *Scientific Data*. 2019;6:96.
27. Seymour CW, Gesten F, Prescott HC, Friedrich ME, Iwashyna TJ, Phillips GS, et al. Time to Treatment and Mortality during Mandated Emergency Care for Sepsis. *New England Journal of Medicine*. 2017;376(23):2235–2244.
28. Vickers AJ, Elkin EB. Decision Curve Analysis: A Novel Method for Evaluating Prediction Models. *Medical Decision Making*. 2006;26(6):565–574.
29. Breiman L, Friedman JH, Olshen RA, Stone CJ. *Classification and Regression Trees*. Belmont, CA: Wadsworth; 1984.

## Ek A. Ek analizler

### A.1 Kayıt uzunluğu kontrolü başka yoğun bakım verilerinde

Kontrol başka açık yoğun bakım verilerinde de beklendiği gibi davranıyor. PhysioNet/CinC 2012 yarışma verisinde [24] (4.000 hasta, her kayıt tasarım gereği 48 saatte kesilmiş, hastane içi ölüm) hiçbir şey bulmuyor: zenginleşme 1,0×'te kalıyor ve zaman hiçbir sinyal taşımıyor. eICU Collaborative Research Database demo verisinde [25] (ABD'de birçok hastaneden 2.507 yoğun bakım yatışı, taburculuk ya da ölümle biten tam yatışlar), 24 saatlik kötüleşme [26] ve yoğun bakım ölümü için kontrol edildiğinde de hiçbir şey bulmuyor: ölümle biten yatışlar biraz daha uzun (medyan 40'a karşı 36 saat), ama zenginleşme ancak yaklaşık 200 saatten sonra 2,4×'e ulaşıyor ve örneklem dışında zaman etiketleri ayırmıyor (çapraz uydurulmuş yalnızca zamana dayalı AUROC 0,45 ve 0,57; PhysioNet 2019'da 0,70). PhysioNet 2019 etiketiyle aynı yolla oluşturulan Sepsis-3 benzeri bir etiketle (demo verisinde neredeyse hiç kültür kaydı olmadığı için enfeksiyon şüphesi olarak ilk sistemik antibiyotik istemi ve kısmi SOFA skorunda en az 2 puanlık artış; 2.507 yatışın 109'u sepsisli) eICU'daki sepsisli yatışlar belirgin biçimde daha uzun (medyan 66'ya karşı 35 saat). Yani gerçek yoğun bakımlarda da kayıt uzunluğu bir miktar sepsis sinyali taşıyor: kontrol *olası* sonucunu veriyor (tek işaret; 168 saatten sonra zenginleşme 3,3×, çapraz uydurulmuş yalnızca zamana dayalı AUROC 0,63). Ancak eICU'nun sepsisli kayıtları ilk pozitif etiketten sonra medyan 64 saat daha sürüyor, PhysioNet 2019'da ise 9 saat; zenginleşme de üçte bir kadar. Sepsisli hastaların daha uzun kalması klinik bir etkidir; başlangıçtan birkaç saat sonra duran kayıtlar ise değildir. Dolayısıyla PhysioNet 2019'daki kısayolun gücü kayıtlarının hazırlanma biçimini yansıtıyor. eICU etiketi küçük bir örneklemde yaklaşık bir etikettir; bu yorumu kanıtlamaktan çok destekler.

### A.2 Alt gruplar, yoğun bakım birimi alanları ve birime özgü eşikler

![Alt grup performansı](../reports/figures/readme/tr/subgroups.png)

Ana modelin alt grupları arasında iç test kümesinde yaşa ya da cinsiyete göre hiçbir fark anlamlı değildi; en düşük grup 80 yaş ve üzeriydi (0,371; 65–79 yaş için 0,485; fark 0,114, GA −0,002 ile 0,230). B hastanesinde dahili yoğun bakım hastaları 0,178, yoğun bakım birimi kayıtlı olmayan hastalar 0,312 aldı (fark 0,134, GA 0,069 ile 0,199); AUROC neredeyse aynıydı (0,688'e karşı 0,675). Fark yanlış alarmlardan geldi (sepsis olmayan hastaların %46'sına karşı %20'sinde alarm). Birim alanları model girdisi ve A hastanesi hastalarının yaklaşık yarısında eksik; bir açıklama, modelin "birim kayıtlı değil" bilgisini düşük risk işareti olarak öğrenmiş olması, bunu aşağıda test ediyoruz. B hastanesinde genç hastaların AUROC'u daha düşüktü (45 yaş altı 0,648, 80 ve üzeri 0,723; fark 0,074, GA 0,010 ile 0,143), ancak bu fark çoklu karşılaştırma düzeltmesinden geçemedi (Ek A.6); yoğun bakım birimi farkı geçti.

Yoğun bakım birimi farkının birim alanlarının kendisinden kaynaklanıp kaynaklanmadığını test etmek için LightGBM'i `Unit1` ve `Unit2` olmadan yeniden eğittik (192 özellik, üç tohum, iki düzenek). Genel utility tohum değişkenliği içinde değişmedi (iç 0,440'a karşı 0,439; B hastanesi 0,268'e karşı 0,255, üç tohumun ortalaması). 42 tohumuyla B hastanesinde dahili yoğun bakım utility'si anlamlı olarak iyileşti (+0,037, GA +0,018 ile +0,057), ancak bu tohumlar arasında tekrarlanmadı (0,178 → 0,174, 0,178 → 0,215, 0,224 → 0,216). Yanlış alarmlar birimler arasında yer değiştirdi (sepsis olmayan hastaların dahili yoğun bakımda %42 → %32'si, cerrahi yoğun bakımda %36 → %48'i), birim içi AUROC değişmedi ve birimi kayıtlı olmayan hastalarla dahili yoğun bakım hastaları arasındaki fark yalnızca 0,115'ten 0,093'e daraldı. Dolayısıyla birim alanları ana neden değil; tüm yoğun bakım türleri için tek bir eşik kullanmak daha olası bir neden.

Ardından modeli sabit tutup yalnızca alarm eşiğini değiştirdik ve B hastanesinin ayrılmış yarısında (10.000 hasta) üç kuralı karşılaştırdık: tek eşik, utility'yi en yükseğe çıkaran birime özgü eşikler ve her birime tek eşiğin genelde verdiği yanlış alarm oranının aynısını veren birime özgü eşikler. Eşikler A hastanesinde ya da B hastanesinin uyarlama havuzundan (Bölüm 3.5) 1.000–10.000 hastada, üç tohumla seçildi. Utility'yi en yükseğe çıkaran birime özgü eşikler yardımcı olmadı (fark −0,001, GA −0,004 ile +0,002, 42 tohumuyla) ve 1.000 yerel hastayla zarar verdi (0,257'ye karşı 0,270). Yerel veride seçilen eşit yanlış alarm eşikleri, birimler arasındaki yanlış alarm farkını 24 yüzde puanından 3'e indirdi; genel yanlış alarm oranını ve zamanında yakalamayı değiştirmedi ve utility'yi düşürmedi (0,277'ye karşı 0,286, üç tohumda da daha yüksek; 42 tohumundaki +0,013'lük fark, GA +0,003 ile +0,022, düzeltmeden sonra anlamlı değildi, Ek A.6); 1.000 yerel hasta yetti. A hastanesinde ayarlanan aynı kural, B hastanesinin cerrahi yoğun bakımında yanlış alarmları ikiye katladı (%69). Birimler arasındaki utility farkı kaldı, çünkü aynı yanlış alarm oranında dahili yoğun bakımda sepsis daha az zamanında yakalandı (%58'e karşı %64 ve %72).

### A.3 Başlangıçtan çok önce gelen alarmlar

Ardından başlangıçtan 12 saatten daha önce gelen alarmların ne olduğunu sorduk; ileride sepsis gelişen hastaları, hiç sepsis gelişmeyen hastalarla yoğun bakımın aynı saatinde karşılaştırdık. Planladığımız karşılaştırmada, yani bütün saatlerde, iç testte 1,56 kat (GA 1,38–1,78), yeni hastanede 1,09 kat (1,07–1,13) daha sık alarmdaydılar. Bu oranları kısayol seyreltmişti: 60. saatten sonra model, iki grubun saatlerinin %95'inde ve %81'inde alarm veriyordu. Bunu gördükten sonra eklediğimiz analizde, yoğun bakımın ilk 48 saatinde oranlar 3,47 (3,01–3,99) ve 2,35 (2,11–2,64) oldu. Oranlar başlangıç yaklaştıkça büyümedi (iç test: başlangıçtan 12–24 saat önce 3,6; 48 saatten daha önce 3,3); yani erken alarmlar yaklaşan olayı değil, daha ağır hastaları işaret ediyor gibi görünüyor. Riskin hastanın kendi ortalamasına göre yükselmesini bekleyen, önceden belirlenmiş kural, aynı sayıda hastayı kaçırmasına izin verilen daha yüksek bir eşikten daha az erken ilk alarm vermedi (+1,8 puan, GA 0,7 ile 3,2, düzeltilmiş p = 0,13); başka hiçbir kural da tabloyu değiştirmedi. Ardından küçük ve önceden planlanmış bir denemeyle, kayıtlarda zamanlamaya dair bir sinyal olup olmadığını sorduk: yalnızca sepsis gelişen hastalarda, başlangıçtan önceki son 12 saati daha önceki saatlerden ayırmak için eğitilen bir model, yoğun bakımın aynı saatinde 0,60 AUROC değerine ulaştı (GA 0,56–0,64; yeni hastanede 0,57, 0,54–0,60); yalnızca yatış bilgilerini gören kontrol modeli 0,56 aldı. Bu skoru alarma eklemek çok erken gelen ilk alarmları azaltmadı; bu nedenle, başlangıca kalan süreyi öngören tam bir model eğitmek için önceden koyduğumuz ölçüt (0,60) kıl payı karşılansa da bu yola devam etmedik.

### A.4 Karar eğrileri

![Karar eğrileri](../reports/figures/decision_curve.png)

Her hastanın ilk 48 saatinde modelin riskine göre hareket etmek, her saatte ya da hiçbir saatte alarm vermekten daha yüksek net fayda sağladı; farkın %95 aralığı iç test setinde %0,5–7,5 risk eşiklerinde sıfırın üzerindeydi (%2'de: ağırlıklı yanlış alarmlar düşüldükten sonra 1.000 saatte 3,8 doğru alarm saati, üstünlüğün GA'sı 2,8–4,8), B hastanesinde ise yalnızca %0,75–4 aralığında (%2'de: 0,8, GA 0,5–1,1). SIRS ≥ 2'nin net faydası yalnızca yaklaşık %2'lik bir eşiğe kadar, yani her doğru alarm için 49 yanlış alarm saati kabul edilebilir olduğunda artıydı; bunun ötesinde hiç alarm vermemekten kötüydü. Model, her iki test setinde %2'den itibaren her eşikte SIRS'ten üstündü; B hastanesinde %1'de ise ikisi ayırt edilemedi. Dolayısıyla bu geriye dönük veride model kendi hastanesinde varsayılan stratejilerden daha yüksek net fayda sağlıyor; olasılıklarının da düşük kaldığı yeni bir hastanede (Bölüm 3.6) ise yalnızca dar bir eşik aralığında.

### A.5 Hiperparametre ayarı

16 LightGBM ayarı üzerinde rastgele bir arama (yaprak sayısı, en küçük yaprak boyu, özellik ve satır oranları, L2 cezası; öğrenme hızı sabit), iç doğrulama ortalama kesinliğine göre değerlendirildiğinde önceden sabitlenen ayarı 11. sıraya koydu (en iyi, daha güçlü düzenlileştirilmiş ayar için 0,145'e karşı 0,136). Aynı eğitim koşullarında ayarlanmış model iç test setinde biraz daha yüksek puan aldı (ilk 48 saat: +0,024, GA 0,000–0,048; düzeltmeden sonra anlamlı değil, Ek A.6). Ancak sabit ayarı yalnızca yeniden eğitmek de (histogram aralıkları farklı bir rastgele satır örnekleminden kurulduğunda) erken durdurmanın 120 yerine 48 ağaçta devreye girmesine yol açtı ve utility'yi 0,044 düşürdü (GA 0,020–0,069); yani ayarlanmış model ana modelden daha iyi değildi. B hastanesinin ilk 48 saatinde ayarlar fark yaratmadı (+0,001, GA −0,011 ile +0,013), eğitim koşusu ise yarattı (yeniden eğitilen iki modelde 0,051, ana modelde 0,012; SIRS 0,023). Her ayarda ilk 48 saatteki yarıya inme ve B hastanesine olan fark sürdü; dolayısıyla sonuçlar ayarlanmamış ayarlara bağlı değil, tek eğitim koşuları arasındaki 0,02–0,04 düzeyindeki utility farkları ise fazla yorumlanmamalı.

### A.6 Çoklu karşılaştırma düzeltmesi

Bu makalenin dayandığı 128 farklı utility ve AUROC farkının hepsini topladık ve dokuz analizin her birinin içinde, en katı okuma olarak da hepsi üzerinden Holm düzeltmesi uyguladık. p değerleri bootstrap aralıklarından normal yaklaşımla hesaplandı; en iyi ile en kötü alt grup arasındaki farklarda önce olası grup çifti sayısıyla çarpıldı. Dokuz grup, sonuçlar bilindikten sonra tanımlandı. Aralığı sıfırı dışlayan 71 farktan 46'sı kendi analizi içinde, 40'ı tüm karşılaştırmalar üzerinden anlamlı kaldı. Ana bulgular ikisinde de ayakta kaldı: iç testin ilk 48 saatinde LightGBM'in SIRS'e, 10.000 yerel hastayla ince ayarın uyarlama yokluğuna ve B hastanesinin ilk 48 saatinde yarışma kazananının LightGBM'e üstünlüğü (hepsinde düzeltilmiş p < 0,001) ile B hastanesindeki yoğun bakım birimi farkı (kendi analizi içinde 0,002, genelde 0,014). Daha küçük üç bulgu ise geçemedi: eşit yanlış alarm eşiklerinin utility kazancı, B hastanesinde yaşa göre AUROC farkı ve hiperparametre ayarının kazancı. İki fark en katı düzeltmeden bile geçti ama eğitim tohumları arasında tutarlı değildi (Bölüm 3.4 ve Ek A.2); yani düzeltme, tekrarlı eğitimi tamamlar, onun yerini tutmaz.

### A.7 Eğitim tohumları ve topluluk

Ana LightGBM'i önceden sabitlenen on tohumla eğittik ve tahminlerinin ortalamasını aldık. Ana modelin (tohum 42) on model içinde en yüksek iç utility'ye sahip olduğu ortaya çıktı: tam kayıtlarda ortalama 0,439 ± 0,008'e karşı 0,451, ilk 48 saatte 0,215 ± 0,012'ye karşı 0,234. B hastanesinin ilk 48 saatinde ise zayıf modeller arasındaydı (0,036 ± 0,030'a karşı 0,012; aralık −0,003 ile 0,070). Topluluk, ilk 48 saatte ortalama tek modeli hem içeride (+0,019, GA 0,008–0,031) hem B hastanesinde (+0,018, GA 0,010–0,027) geçti; A hastanesinin kendi test hastalarında kazanç ölçülebilir değildi. B hastanesinde topluluk SIRS'ten biraz daha iyiydi (0,054'e karşı 0,023; +0,030, GA 0,008–0,051; bu analiz içinde Holm düzeltmeli p = 0,039, Ek A.6'daki karşılaştırmalarla birlikte düzeltilirse anlamlı değil).

B hastanesinde tohumlar arasındaki yayılım, erken durdurmanın devreye girdiği ağaç sayısını izledi (69–284; utility ile sıra korelasyonu −0,94). Aynı modelleri sabit uzunluklarda kesmek bu yorumu destekliyor: 50 ağaçta on modelin hepsi B hastanesinin ilk 48 saatinde 0,077–0,093 aldı, yeterince uzun olan beş model 200 ağaçta 0,008–0,024'e düştü; A hastanesindeki utility ise az değişti (0,173'e karşı 0,162). Sonraki ağaçlar büyük olasılıkla A hastanesine özgü, aktarılmayan ayrıntıları öğreniyor ve aynı hastaneden gelen doğrulama verisi bunu pek göstermiyor. Bu, B hastanesinin sonuçları görüldükten sonra incelendi; 50 ağaç bir açıklamadır, ayarlanmış bir değer değil.

### A.8 Yeni hastane kullanılmadan seçilen kısa modeller

Ardından A hastanesinin kendi verisinin kısa modelleri gösterip gösteremeyeceğini sorduk. On tohumun her birinde bir standart hata kuralını [29] uyguladık: doğrulama ortalama kesinliği en iyisinden en fazla bir standart hata (hasta düzeyinde bootstrap) uzakta olan en az ağaçlı model. Kural ve seçtiği uzunluk aralığı, test kümeleri puanlanmadan önce deponun geçmişine kaydedildi. Kural 10–30 ağaç bıraktı. B hastanesinin ilk 48 saatinde utility 0,036 ± 0,030'dan 0,073 ± 0,009'a yükseldi (+0,037, GA 0,024–0,050; on tohumun dokuzu iyileşti, hepsi SIRS'in üzerindeydi). Bunun bedeli kendi hastanelerindeki performans oldu: ilk 48 saatte iç utility 0,215'ten 0,169'a düştü (−0,047, GA −0,063 ile −0,031); yalnızca A hastanesinde kayıp daha küçüktü ve anlamlı değildi (−0,018, GA −0,046 ile +0,009). Sonuç, 5.000 yerel hastayla ince ayarın (0,134) oldukça altında kaldı. Kural B hastanesini kullanmadı, ancak fikir onu kullanan Ek A.7'den geldi; bu yüzden başka bir yerde sınanması gerekiyordu.

### A.9 Ters yön

Deneyi B hastanesinden A hastanesine tekrarladık: B hastanesinde eğitilen on model, onun doğrulama hastalarına uygulanan aynı kural ve yeni hastane olarak A hastanesinin tamamı. B hastanesinde eğitilen hiçbir model orada daha önce puanlanmamıştı ve ana karşılaştırma (kural eksi erken durdurma, on tohumun ortalaması, ilk 48 saat) eğitimden önce depoya kaydedildi. Kural başarısız oldu. A hastanesinin ilk 48 saatindeki utility 0,043 ± 0,015'ten 0,006 ± 0,032'ye düştü (−0,037, GA −0,045 ile −0,028; on tohumun sekizi kötüleşti); bu, öbür yöndeki kazanç kadar büyük bir değişim. Erken durdurma B hastanesinde zaten daha az ağaç bırakmıştı (35–108) ve orada ağaç sayısının A hastanesindeki utility ile ilişkisi yoktu (sıra korelasyonu 0,02; öbür yönde −0,94); yani kural, fazlası olmayan modelleri kesmiş olabilir. Bu nedenle kısa eğitimi bir çözüm olarak önermiyoruz. Aktarımın zayıflığı ise iki yönde de sürdü: ilk 48 saatte B hastanesinde eğitilen modeller kendi hastanesinde 0,272, A hastanesinde 0,043; A hastanesinde eğitilenler kendi hastanesinde 0,171, B hastanesinde 0,036 aldı.
