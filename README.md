# YOLOv8 ile İş Güvenliği Ekipmanı (İSG) Nesne Tanıma

Bu proje, **YOLOv8** kullanarak inşaat/iş sahalarındaki kişisel koruyucu donanımları (baret/kask ve güvenlik yeleği) otomatik olarak tespit eden bir nesne tanıma modelidir. Model, Roboflow üzerinden alınan bir veri seti ile eğitilmiş ve performansı çeşitli metriklerle (mAP, Precision, Recall, F1) değerlendirilmiştir.

> Tasarım Projesi kapsamında geliştirilmiştir.

## 📋 Proje Hakkında

- **Görev:** Nesne tespiti (object detection)
- **Model:** YOLOv8m (Ultralytics)
- **Sınıflar:** Hardhat (Baret/Kask), Safety Vest (Güvenlik Yeleği)
- **Eğitim ortamı:** Google Colab (GPU)
- **Veri seti:** Roboflow (APD-Detection)

## 📁 Dosya Yapısı

```
.
├── hardhat_detection_yolov8.ipynb            # Eğitim, değerlendirme ve görselleştirme kodları
├── REPORT.md                                  # Proje raporu (GitHub'da görüntülenebilir)
├── YOLOv8_Nesne_Tanima_Rapor_final.SONN.docx  # Proje raporu (Word)
├── images/                                    # Rapor görselleri (grafikler, sonuçlar)
├── requirements.txt                           # Python bağımlılıkları
├── .gitignore
├── LICENSE
└── README.md
```

Projenin detaylı raporu için **[REPORT.md](REPORT.md)** dosyasına bakabilirsiniz.

## 🚀 Kurulum ve Çalıştırma

### 1. Depoyu klonlayın
```bash
git clone https://github.com/<kullanici-adi>/YOLOv8-Nesne-Tanima.git
cd YOLOv8-Nesne-Tanima
```

### 2. Bağımlılıkları yükleyin
```bash
pip install -r requirements.txt
```

### 3. Veri setini indirin
Notebook içinde Roboflow üzerinden veri seti indirilmektedir. Kendi
[Roboflow API anahtarınızı](https://docs.roboflow.com/api-reference/authentication)
alıp ilgili hücredeki `YOUR_ROBOFLOW_API_KEY` ifadesinin yerine yazın:

```python
from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_ROBOFLOW_API_KEY")
project = rf.workspace("intern-spil").project("apd-detection-d06hm")
dataset = project.version(1).download("yolov8")
```

> ⚠️ **Güvenlik notu:** API anahtarınızı asla depoya commit'lemeyin. Tercihen
> ortam değişkeni (`os.environ["ROBOFLOW_API_KEY"]`) olarak kullanın.

### 4. Notebook'u çalıştırın
`hardhat_detection_yolov8.ipynb` dosyasını Jupyter veya Google Colab'da açıp
hücreleri sırasıyla çalıştırabilirsiniz.

## 🏋️ Model Eğitimi

Eğitim, Ultralytics CLI ile yapılmaktadır:

```bash
yolo task=detect mode=train model=yolov8m.pt data=data.yaml \
     epochs=200 batch=32 imgsz=640 patience=10 plots=True
```

## 📊 Değerlendirme

Notebook, aşağıdaki çıktıları üretir:
- Eğitim/doğrulama kayıp (loss) grafikleri
- Confusion matrix
- Precision-Recall eğrileri (sınıf bazında)
- mAP@0.5, mAP@0.5:0.95, Precision, Recall ve F1 skorları
- Test görselleri üzerinde tespit sonuçları

## 🛠️ Kullanılan Teknolojiler

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- PyTorch
- Roboflow
- OpenCV, Matplotlib, Pandas, scikit-learn

## 📄 Lisans

Bu proje [MIT Lisansı](LICENSE) ile lisanslanmıştır.
