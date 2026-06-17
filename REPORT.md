# Kişisel Koruyucu Donanım Tespiti için YOLOv8 Tabanlı Nesne Tanıma Modeli — Rapor

**Öğrenci Adı:** Emre YALÇIN
**Öğrenci No:** 21406601059
**Tarih:** 7.07.2025

---

## İçindekiler

- [1. Giriş](#1-giriş)
  - [1.1. Problemin Tanımı ve Önemi](#11-problemin-tanımı-ve-önemi)
  - [1.2. Projenin Amacı ve Kapsamı](#12-projenin-amacı-ve-kapsamı)
- [2. Veri Seti ve Ön İşleme](#2-veri-seti-ve-ön-i̇şleme)
  - [2.1. Veri Setinin Tanımı ve Yapısı](#21-veri-setinin-tanımı-ve-yapısı)
  - [2.2. Veri Artırımı (Data Augmentation)](#22-veri-artırımı-data-augmentation)
  - [2.3. Veri Ön İşleme ve Bölütleme](#23-veri-ön-i̇şleme-ve-bölütleme)
- [3. Model Mimarisi ve Seçimi](#3-model-mimarisi-ve-seçimi)
- [4. Eğitim Süreci ve Parametreler](#4-eğitim-süreci-ve-parametreler)
- [5. Deneysel Sonuçlar ve Analiz](#5-deneysel-sonuçlar-ve-analiz)
  - [5.1. Eğitim ve Doğrulama Hatası Analizi](#51-eğitim-ve-doğrulama-hatası-analizi)
  - [5.2. Kantitatif Performans Analizi](#52-kantitatif-performans-analizi)
  - [5.3. Kesinlik-Duyarlılık (Precision-Recall) Eğrisi Analizi](#53-kesinlik-duyarlılık-precision-recall-eğrisi-analizi)
  - [5.4. Karmaşıklık Matrisi (Confusion Matrix) Analizi](#54-karmaşıklık-matrisi-confusion-matrix-analizi)
  - [5.5. Veri Seti Etiket ve Sınırlayıcı Kutu Dağılım Grafikleri](#55-veri-seti-etiket-ve-sınırlayıcı-kutu-dağılım-grafikleri)
  - [5.6. Örnek Tespitli Görseller](#56-örnek-tespitli-görseller)
- [Kaynakça](#kaynakça)

---

## 1. Giriş

### 1.1. Problemin Tanımı ve Önemi

İnşaat sektörü, doğası gereği yüksek risk taşıyan ve iş kazalarının sıkça yaşandığı bir endüstridir. Bu sektörde iş güvenliğinin sağlanması, hem yasal bir zorunluluk hem de insan hayatını korumak adına hayati bir sorumluluktur. Özellikle baş ve gövdeye yönelik yaralanmaları önlemek amacıyla tasarlanmış kişisel koruyucu donanımların (KKD) başında koruyucu baret (Helmet), yüksek görünürlüklü yelek (Vest), koruyucu eldivenler (Gloves) ve koruyucu ayakkabılar (Boots) gelmektedir. Bu ekipmanların şantiye sahasında çalışan tüm personel tarafından kesintisiz olarak kullanılması, kaza riskini önemli ölçüde azaltmaktadır.

Geleneksel denetim yöntemleri, güvenlik sorumlularının sahayı fiziksel olarak gezerek yaptığı gözlemlere dayanmaktadır. Ancak bu yöntemler, geniş ve dinamik şantiye alanlarında sürekli denetim sağlamanın zorluğu, denetimin zaman ve maliyet açısından verimsiz olması ve insan kaynaklı gözden kaçırma hatalarına açık olması gibi önemli kısıtlamalara sahiptir. Bu noktada, denetim süreçlerini otomatize eden, objektif ve sürekli izleme sağlayabilen teknolojik çözümlere ihtiyaç duyulmaktadır.

### 1.2. Projenin Amacı ve Kapsamı

Bu projenin temel amacı, derin öğrenme tabanlı, güncel bir nesne tanıma modeli olan YOLOv8'i kullanarak şantiye alanlarındaki kişisel koruyucu donanım kullanımını otomatik olarak denetleyen akıllı bir sistem geliştirmektir. Proje, insan gözetiminin getirdiği kısıtlamaları aşarak hızlı, güvenilir ve 7/24 çalışabilen bir denetim mekanizması oluşturmayı hedeflemektedir.

Proje kapsamında gerçekleştirilmesi hedeflenen temel çıktılar şunlardır:

- **Yüksek Başarımlı Model Geliştirme:** YOLOv8 mimarisi kullanılarak baret ve yelek nesnelerini %95'in üzerinde bir ortalama kesinlik (mAP) değeriyle tespit edebilen bir modelin eğitilmesi.
- **Kapsamlı Veri Seti ile Eğitim:** Modelin farklı senaryolara (farklı ışık koşulları, kamera açıları, nesne boyutları) karşı genelleme yeteneğini artırmak için geniş ve çeşitlendirilmiş bir veri seti ile eğitilmesi.
- **Veri Artırımı Uygulamaları:** Modelin dayanıklılığını (robustness) artırmak ve ezberlemeyi (overfitting) önlemek amacıyla veri artırımı (data augmentation) tekniklerinin etkin bir şekilde kullanılması.

Nihai hedef, geliştirilen sistemin sahada gerçek zamanlı denetim yapabilecek bir doğruluk ve hız düzeyine ulaşarak iş güvenliği kültürüne teknolojik bir katkı sunmasıdır.

## 2. Veri Seti ve Ön İşleme

Modelin performansı, üzerinde eğitildiği verinin kalitesi ve çeşitliliği ile doğrudan ilişkilidir. Bu bölümde, projede kullanılan veri setinin özellikleri, uygulanan veri artırımı ve ön işleme adımları detaylandırılmaktadır.

### 2.1. Veri Setinin Tanımı ve Yapısı

Projenin temelini, çeşitli şantiye ortamlarından toplanmış, farklı ışık, hava koşulları ve arka plan karmaşıklığı içeren açık kaynaklı görseller oluşturmaktadır. Bu temel veri seti, başlangıçta yaklaşık 6500 adet etiketlenmiş nesne örneği içermektedir.

Veri seti, iş güvenliği denetimi hedefine yönelik olarak dört temel nesne sınıfını içerecek şekilde etiketlenmiştir:

- **Helmet:** Koruyucu baretleri temsil eden sınıf.
- **Vest:** Yüksek görünürlüklü uyarı yeleklerini temsil eden sınıf.
- **Boots:** Koruyucu ayakkabıyı temsil eden sınıf.
- **Gloves:** Koruyucu eldiveni temsil eden sınıf.

### 2.2. Veri Artırımı (Data Augmentation)

Modelin daha önce karşılaşmadığı durumlara karşı genelleme yeteneğini artırmak ve eğitim verisindeki çeşitliliği maksimize etmek amacıyla veri artırımı teknikleri uygulanmıştır. Bu süreç, mevcut görüntülerin geometrik ve fotometrik olarak dönüştürülmesiyle sentetik fakat gerçekçi yeni örnekler oluşturulmasını içerir. Uygulanan başlıca veri artırımı teknikleri Tablo 1'de verilmiştir.

**Tablo 1. Uygulanan augmentasyon işlemleri**

| Augmentasyon Tekniği | Parametreler / Açıklama |
|---|---|
| Zoom (Yakınlaştırma) | Minimum: %0 – Maksimum: %20 |
| Döndürme (Rotation) | -15° ile +15° arasında rastgele dönüş |
| Kaydırma (Shear) | Yatay: ±10° – Dikey: ±10° |
| Parlaklık Değişimi | -%15 ile +%15 arasında rastgele parlaklık varyasyonu |

Bu augmentasyon işlemleri sayesinde model, farklı ışık koşulları, pozisyonlar, kamera açıları ve sahne yapıları karşısında daha dayanıklı hale getirilmiş; böylece overfitting riski azaltılmış ve genelleme başarısı artırılmıştır.

### 2.3. Veri Ön İşleme ve Bölütleme

Model eğitimine geçilmeden önce veri seti üzerinde aşağıdaki standart ön işleme ve yapılandırma adımları uygulanmıştır:

- **Yeniden Boyutlandırma:** Tüm görseller, modelin giriş katmanıyla uyumlu olacak şekilde 640x640 piksel boyutuna getirilmiştir.
- **Etiketleme Formatı:** Tüm nesneler, YOLO'nun standart etiket formatı olan `.txt` dosyalarıyla etiketlenmiştir. Her bir `.txt` dosyası, `[sınıf_indeksi] [x_merkez] [y_merkez] [genişlik] [yükseklik]` formatında normalize edilmiş koordinatları içerir.
- **Normalizasyon:** Görüntülerdeki piksel değerleri, [0, 1] aralığına getirilerek normalize edilmiş ve bu sayede eğitim sürecinin daha kararlı olması sağlanmıştır.
- **Veri Bölütleme:** Modelin performansını objektif bir şekilde değerlendirebilmek için veri seti; eğitim (training), doğrulama (validation) ve test (test) olmak üzere üç alt kümeye ayrılmıştır:
  - **Eğitim Seti (%70):** Modelin ağırlıklarını (weights) öğrenmesi için kullanılan ana veri kümesi.
  - **Doğrulama Seti (%15):** Her epoch sonunda modelin performansını izlemek, hiperparametre optimizasyonu yapmak ve ezberlemeyi tespit etmek için kullanılan veri kümesi.
  - **Test Seti (%15):** Eğitim süreci tamamen bittikten sonra modelin nihai ve tarafsız performansını ölçmek için kullanılan, modelin daha önce hiç görmediği veri kümesi.

## 3. Model Mimarisi ve Seçimi

Projenin, şantiye ortamında gerçek zamanlı denetim yapabilmesi için yüksek hız ve doğruluk sunan bir modele ihtiyaç duyulmaktadır. Bu gereksinimi en iyi karşılayan yaklaşım, nesneleri tek bir sinir ağı geçişinde tespit edebilen tek aşamalı (one-stage) modellerdir. Bu nedenle, alanında en güncel ve verimli mimarilerden biri olan YOLOv8 algoritması projede kullanılmak üzere seçilmiştir.

YOLOv8 mimarisi, üç temel bileşen üzerine kuruludur:

- **Omurga (Backbone):** Görüntüden anlamsal özellik haritaları çıkaran CSP tabanlı ana gövde.
- **Boyun (Neck):** Farklı seviyelerdeki özellikleri birleştirerek modelin hem küçük hem de büyük nesneleri algılamasını sağlayan katman.
- **Kafa (Head):** İşlenmiş özellikleri kullanarak nesnelerin sınıfını ve konumunu nihai olarak tahmin eden çıkış katmanı.

YOLOv8'i önceki sürümlerden ayıran en önemli mimari yenilikler, tespit sürecini basitleştiren anchor-free (çapa kutusuz) tasarımı ve model doğruluğunu artıran ayrıştırılmış kafa (decoupled head) yapısıdır. Bu özellikler, modeli daha esnek, hızlı ve verimli kılar.

Proje kapsamında, YOLOv8 ailesi içinden **YOLOv8m (Medium)** versiyonu kullanılmıştır. Yaklaşık 26.4 milyon parametre ile orta boyuttadır. Bu model, iş güvenliği gibi hassas bir konuda gereken yüksek tespit doğruluğu ile gerçek zamanlı işlem hızı arasında optimum bir denge sunduğu için tercih edilmiştir.

## 4. Eğitim Süreci ve Parametreler

Modelin eğitimi, projenin hedeflerine ulaşmak için belirli parametreler ve donanım altyapısı kullanılarak gerçekleştirilmiştir. Eğitim sürecinin tekrarlanabilirliğini ve şeffaflığını sağlamak amacıyla kullanılan temel yapılandırma Tablo 2'de özetlenmiştir.

**Tablo 2. Eğitim parametreleri**

| Parametre / Özellik | Değer / Açıklama |
|---|---|
| Model | YOLOv8m |
| Giriş Görüntü Boyutu | 640 x 640 piksel |
| Epoch Sayısı (Planlanan) | 200 |
| Batch Size | 32 |
| Optimizatör | AdamW (YOLOv8 varsayılanı) |
| Early Stopping (Patience) | 10 epoch |
| Donanım (GPU) | NVIDIA A100-SXM4-40GB |
| Yazılım ve Kütüphaneler | Python 3.11, PyTorch 2.6, Ultralytics 8.3 |

Eğitim, doğrulama seti üzerindeki metriklerde 10 epoch boyunca bir iyileşme görülmediğinde otomatik olarak duracak şekilde (Early Stopping) ayarlanmıştır. Bu yöntem, modelin ezberleme (overfitting) yapmasını önler ve en iyi performansı gösteren model ağırlıklarının kaydedilmesini sağlar. Nitekim eğitim, 96. epoch'ta otomatik olarak sonlanmış ve en iyi sonuçların elde edildiği 86. epoch'taki model ağırlıkları (`best.pt`) nihai model olarak kaydedilmiştir.

## 5. Deneysel Sonuçlar ve Analiz

Bu bölümde, önceki bölümlerde tanımlanan metodolojiye uygun olarak şantiye veri seti üzerinde eğitilen YOLOv8m modelinin deneysel sonuçları ve performans analizi sunulmaktadır. Analiz, modelin başarısını hem kantitatif (sayısal) hem de niteliksel (görsel) olarak ortaya koymak amacıyla birkaç ana eksende gerçekleştirilmiştir. İlk olarak, modelin eğitim süreci kayıp (loss) grafikleri üzerinden incelenerek öğrenme davranışı değerlendirilmiştir. Ardından, modelin nesne tanıma performansı; kesinlik (precision), duyarlılık (recall) ve ortalama kesinlik (mAP) gibi standart metriklerle ölçülmüştür. Modelin sınıflandırma yeteneklerini daha derinden anlamak için Karmaşıklık Matrisi (Confusion Matrix) ve Kesinlik-Duyarlılık (Precision-Recall) eğrisi gibi görsel araçlar kullanılmıştır. Son olarak, modelin gerçek dünya görüntülerindeki performansı, başarılı ve zorlandığı tespit örnekleri üzerinden görsel olarak incelenmiştir.

### 5.1. Eğitim ve Doğrulama Hatası Analizi

Modelin öğrenme davranışını ve kararlılığını anlamak için eğitim sürecindeki kayıp (loss) değerlerinin değişimi incelenmiştir. Şekil 1'de sunulan grafik, modelin eğitim ve doğrulama setleri üzerindeki performansını epoch'lar boyunca göstermektedir.

![Şekil 1 — Eğitim ve doğrulama hatası grafiği](images/sekil1_egitim_dogrulama_kayip.png)

*Şekil 1. Eğitim ve doğrulama hatası grafiği*

Grafiğin genel analizi, tüm kayıp metriklerinin (box, class, dfl) süreç boyunca istikrarlı bir şekilde azaldığını, bu durumun da modelin veri setindeki desenleri başarılı bir şekilde öğrendiğini kanıtladığını göstermektedir. Eğrilerin sonlara doğru yataylaşması, modelin kararlı bir noktaya yakınsadığını (converge) işaret etmektedir.

Grafikte dikkat çeken önemli bir nokta, eğitim ve doğrulama kayıp eğrileri arasındaki boşluktur (gap). Özellikle `box_loss` ve `dfl_loss` metriklerinde, eğitim kaybı düşmeye devam ederken doğrulama kaybının belirli bir noktadan sonra yatay bir seyre girmesi, modelin eğitim verilerini ezberlemeye başladığı hafif bir ezberleme (overfitting) eğiliminin başlangıcını göstermektedir.

Ancak bu durum, projede uygulanan etkin bir eğitim stratejisi ile başarılı bir şekilde yönetilmiştir. Eğitim, `patience=10` olarak ayarlanan Erken Durdurma (Early Stopping) mekanizması ile kontrol edilmiştir. Nitekim eğitim 96. epoch'ta sonlanmış ve en düşük doğrulama kaybının elde edildiği 86. epoch'taki model ağırlıkları en iyi model (`best.pt`) olarak kaydedilmiştir.

### 5.2. Kantitatif Performans Analizi

Modelin eğitim süreci başarıyla tamamlandıktan sonra, nihai modelin başarımı daha önce hiç görmediği test veri seti üzerinde değerlendirilmiştir. Bu değerlendirme, modelin gerçek dünya verileri üzerindeki genelleme yeteneğini tarafsız şekilde ölçmek açısından kritik öneme sahiptir.

**Tablo 3. Test seti üzerinde sınıf bazlı performans metrikleri**

| Sınıf (Class) | Görüntü Sayısı | Nesne Sayısı | Precision (P) | Recall (R) | mAP50 | mAP50-95 | Dice Score |
|---|---|---|---|---|---|---|---|
| Tümü (All) | 768 | 3391 | 0.931 | 0.964 | 0.942 | 0.803 | 0.946 |
| Boots | 539 | 1110 | 0.978 | 0.980 | 0.989 | 0.830 | 0.979 |
| Gloves | 428 | 748 | 0.803 | 0.949 | 0.811 | 0.601 | 0.870 |
| Helmet | 540 | 625 | 0.962 | 0.967 | 0.983 | 0.854 | 0.964 |
| Vest | 693 | 908 | 0.981 | 0.961 | 0.985 | 0.926 | 0.971 |

Tablo 3'te sunulan sonuçlara göre, geliştirilen YOLOv8m tabanlı model, %94.2 mAP@0.5 ve %94.6 Dice Score ortalamalarıyla nesne tespiti görevinde yüksek doğruluk ve konumsal isabet sağlamıştır.

Sınıf bazlı değerlendirmede:

- **Helmet (baret)** sınıfında model, %96.2 precision, %96.7 recall ve %96.4 Dice Score ile neredeyse kusursuz bir başarı elde etmiştir.
- **Vest (yelek)** sınıfı da %98.5 mAP@0.5 ve %97.1 Dice Score ile farklı pozisyonlarda dahi başarılı sonuçlar vermiştir.
- **Boots** sınıfında %98.9 mAP@0.5 ve %97.9 Dice Score değeri, bu nesnenin de yüksek doğrulukla tespit edildiğini göstermektedir.
- **Gloves (eldiven)** sınıfı için %80.3 precision, %87.0 Dice Score ve %81.1 mAP@0.5 gibi nispeten daha düşük skorlar elde edilmiştir. Bu durum, eldivenlerin çeşitliliği ve arka planla benzerliği nedeniyle modelin bu sınıfı ayırt etmekte daha fazla zorlandığını göstermektedir.

Genel olarak, bu performans değerleri, geliştirilen sistemin şantiye ortamında otomatik ve güvenilir güvenlik denetimi için hazır ve etkili bir çözüm sunduğunu güçlü biçimde doğrulamaktadır.

### 5.3. Kesinlik-Duyarlılık (Precision-Recall) Eğrisi Analizi

Modelin sınıflandırma gücünü ve farklı güven eşiklerindeki davranışını görselleştirmek için Kesinlik-Duyarlılık (P-R) eğrisi incelenmiştir.

![Şekil 2 — Precision-Recall eğrisi](images/sekil2_precision_recall.png)

*Şekil 2. Kesinlik-Duyarlılık (Precision-Recall) Eğrisi*

İdeal bir P-R eğrisi, grafiğin sağ üst köşesine yakın bir rota izler. Bu durum, modelin aynı anda hem yüksek kesinliğe (az sayıda yanlış alarm) hem de yüksek duyarlılığa (az sayıda gözden kaçırma) ulaşabildiğinin net bir göstergesidir.

Grafiği incelediğimizde, 'Helmet' ve 'Vest' sınıflarına ait eğrilerin bu ideal rotaya oldukça yakın bir seyir izlediği açıkça görülmektedir. Özellikle 'Helmet' ve 'Vest' sınıflarının yanı sıra 'Boots' sınıfının da çok yüksek performans sergilediği, eğrilerinin neredeyse üst sınırda (precision = 1.0) kaldığı ve AUC değerlerinin 0.97'nin üzerinde olmasıyla kanıtlanmaktadır.

Bununla birlikte, 'Gloves' sınıfının diğerlerine kıyasla biraz daha düşük bir performans gösterdiği (AUC değeri 0.840) gözlemlenmektedir. Genel olarak tüm sınıflar için elde edilen 0.941 mAP@0.5 değeri, modelin ortalama olarak yüksek bir başarıya sahip olduğunu doğrulamaktadır.

### 5.4. Karmaşıklık Matrisi (Confusion Matrix) Analizi

Karmaşıklık matrisi, modelin sınıflandırma performansını görselleştirmek ve ne tür hatalar yaptığını detaylı olarak anlamak için kullanılır. Matrisin dikey ekseni modelin tahminlerini, yatay ekseni ise gerçek etiketleri temsil eder.

![Şekil 3 — Confusion Matrix](images/sekil3_confusion_matrix.png)

*Şekil 3. Confusion Matrix*

Şekil 3'teki matris incelendiğinde aşağıdaki temel sonuçlar çıkarılmaktadır:

- Matrisin ana köşegenindeki yüksek sayılar, modelin 'Boots' (512), 'Gloves' (329), 'Helmet' (275) ve 'Vest' (402) sınıflarını büyük ölçüde doğru tahmin ettiğini gösterir.
- Modelin "background" olarak tahmin ettiği hatalar (yanlış pozitifler) oldukça düşüktür; bu, sistemin az sayıda gereksiz uyarı verdiğini (yüksek kesinlik) gösterir. Özellikle 'Vest' sınıfının sadece 1 kez yanlış tahmin edilmesi, bu sınıf için neredeyse mükemmel bir kesinliğe işaret eder.
- Gerçek KKD'leri "background" olarak gözden kaçırma (yanlış negatifler) durumunda en belirgin gözden kaçırma 'Gloves' sınıfında (80 adet) görülmektedir; diğer kritik sınıflar için bu tür hatalar oldukça düşüktür.

Genel olarak, karmaşıklık matrisi, modelin iş güvenliği uygulaması için oldukça güvenilir ve yüksek performanslı olduğunu açıkça ortaya koymaktadır.

### 5.5. Veri Seti Etiket ve Sınırlayıcı Kutu Dağılım Grafikleri

Modelin performansı, üzerinde eğitildiği veri setinin istatistiksel özellikleriyle yakından ilişkilidir. Bu bölümde, veri setindeki etiketlerin dağılımı, konumları ve boyutları incelenerek modelin öğrenme ortamı analiz edilmiştir.

![Şekil 4 — Etiket ve bounding box dağılım grafikleri](images/sekil4_etiket_dagilimi.jpeg)

*Şekil 4. Veri Seti Etiket ve Sınırlayıcı Kutu (Bounding Box) Dağılım Grafikleri*

**5.5.1. Etiket Dağılımı (Üst Sol — Instances per Class):** Bu bar grafiği, veri setindeki her bir sınıfa ait toplam nesne sayısını gösterir. 'Boots' sınıfı en fazla, 'Helmet' sınıfı ise en az örneğe sahiptir. Bu dağılım sınıflar arasında belirgin bir dengesizlik olduğunu gösterir; ancak model bu dengesizliğe rağmen tüm kritik sınıflarda yüksek ve dengeli bir başarı elde etmiştir.

**5.5.2. Konum Yoğunluğu (Alt Sol — Bounding Box Centers):** Nesne merkezlerinin büyük ölçüde görüntünün merkez bölgesinde (yaklaşık x=0.5, y=0.4–0.6) yoğunlaştığı görülmektedir; bu, nesnelerin genellikle kadrajın ortasına konumlandırılarak fotoğraflandığını gösterir.

**5.5.3. Boyut Dağılımı (Alt Sağ — Bounding Box Sizes):** Noktaların sol alttan sağ üste doğru bir çizgi etrafında kümelenmesi, nesne genişliği ve yüksekliği arasında güçlü bir pozitif korelasyon olduğunu ortaya koyar. Farklı boyutlardaki nesne kümeleri, veri setinin ölçek açısından çeşitli olduğunu doğrular.

**5.5.4. Konum ve Boyut Örtüşmesi (Üst Sağ — All Bounding Boxes):** Tüm sınırlayıcı kutuları üst üste bindirerek genel bir bakış sunar ve diğer grafiklerin bulgularını özetler.

Özetle, veri seti istatistikleri modelin ölçek ve boyut açısından zengin bir veriyle eğitildiğini göstermektedir. Sınıflar arası dengesizlik ve nesne konumlarında merkezi bir eğilim bulunmasına rağmen modelin sergilediği yüksek performans, genelleme yeteneğinin gücünü kanıtlamaktadır.

### 5.6. Örnek Tespitli Görseller

Aşağıda, modelin test görüntüleri üzerindeki örnek tespit sonuçları sunulmaktadır.

![Şekil 5a — Örnek tespit](images/sekil5_ornek_tespit_1.png)
![Şekil 5b — Örnek tespit](images/sekil5_ornek_tespit_2.png)
![Şekil 5c — Örnek tespit](images/sekil5_ornek_tespit_3.jpeg)

*Şekil 5. Örnek tespitli görseller*

## Kaynakça

[1] Jocher, G., Chaurasia, A., & Qiu, J. (2023). *YOLO by Ultralytics* [Yazılım]. https://github.com/ultralytics/ultralytics

[2] Roboflow. (2022). *Construction Site Safety Dataset* [Veri Seti]. https://universe.roboflow.com/roboflow-100/construction-site-safety

[3] L, A. J. (2020). *Hard Hat Detection Dataset* [Veri Seti]. Kaggle. https://www.kaggle.com/datasets/andrewmvd/hard-hat-detection

[4] Nelson, J. (2023). *How to Train YOLOv8 on a Custom Dataset.* Roboflow Blog. https://blog.roboflow.com/how-to-train-yolov8-on-a-custom-dataset/

[5] Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You Only Look Once: Unified, Real-Time Object Detection. *Proceedings of the IEEE CVPR*, 779-788.

[6] Wu, D., Chen, Y., & Lv, Y. (2022). Real-Time Detection of Personal Protective Equipment Using YOLOv5. *Micromachines*, 13(11), 1836.

[7] Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *Advances in Neural Information Processing Systems (NeurIPS)*, 8024-8035.

[8] Solawetz, J. (2020). *What is a Confusion Matrix?* Roboflow Blog. https://blog.roboflow.com/what-is-a-confusion-matrix/
