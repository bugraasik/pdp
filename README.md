# Gray-Scott: CPU ve GPU'da hızlandırma (PDP dersi projesi)

Aynı simülasyonu Python, NumPy, Numba, JAX, CuPy ve cuPyNumeric ile yazdık, sonuçların aynı olduğunu test ettik ve hızlarını karşılaştırdık. 1080 × 1920 ızgarada 1000 adım, dersteki NumPy koduyla 85 saniye sürüyor. En iyi CPU sürümü bunu 0,46 saniyeye, en iyi GPU sürümü 0,054 saniyeye indiriyor.

Projeyi ilk kez açıyorsan önce [ANLATIM.md](ANLATIM.md) dosyasını oku. Konuyu sıfırdan, basit bir dille anlatıyor.

## Yapılacaklar

Kod, testler, ölçümler, rapor ve sunum hazır. Kalanlar:

**Teslimden önce**

- [ ] Rapora ekip üyelerini, öğrenci numaralarını ve ders adını ekle (`teslim/Rapor_Gray_Scott.docx`, şu an tek isim var)
- [ ] Sunumun ilk slaydına aynı bilgileri ekle (`teslim/Sunum_Gray_Scott.pptx`, şu an hiç isim yok)
- [ ] Raporu ve sunumu baştan sona oku, anlamadığın yeri ekipte sor
- [ ] İki dosyanın PDF'ini yeniden kaydet (Dosya > Farklı Kaydet > PDF)
- [ ] Hocanın istediği teslim biçimini ve tarihini kontrol et

**Sunumdan önce**

- [ ] [ANLATIM.md](ANLATIM.md) dosyasını herkes okusun, özellikle 8. bölümdeki olası soruları
- [ ] 11 slaytı aranızda paylaşın
- [ ] Süre tutarak en az bir prova yapın (her slaytın altında İngilizce konuşma notu var)
- [ ] `results/gray_scott.mp4` videosunun sunum yapılacak bilgisayarda açıldığını kontrol edin

## Hangi dosya ne?

| Dosya | İçinde ne var? |
|---|---|
| `teslim/` | Hocaya verilecek rapor (Word, PDF) ve sunum (PowerPoint, PDF) |
| `ANLATIM.md` | Bizim için Türkçe anlatım, konuşma metni, olası sorular |
| `Gray_Scott_Optimization.ipynb` | Ana notebook: kodlar, süreler, grafikler |
| `gray_scott.py` | Bütün sürümlerin kodu |
| `benchmark.py` | Süre ölçümleri |
| `make_figures.py` | Grafikleri ve videoyu üretir |
| `tests/` | Her sürüm ders koduyla aynı sonucu veriyor mu? |
| `ders_kodu/` | Derste verilen notebook, testler bunu kullanıyor |
| `results/`, `figures/` | Ölçüm sonuçları, video ve grafikler |
| `PDP_Project Options.txt` | Ödev metni, biz 1. seçeneği yaptık |

## Başka bilgisayarda açma

```
git clone https://github.com/bugraasik/pdp.git
cd pdp
```

Raporu, sunumu ve notebook'u okumak için bu kadarı yeterli. GitHub, notebook'u tarayıcıda da gösterir.

### Kodu çalıştırmak istersen (Windows)

[Python 3.13](https://www.python.org/downloads/) kur, sonra proje klasöründe:

```
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

`py` komutu bulunamazsa yerine `python` yaz (`python -m venv .venv`).

| Ne yapmak istiyorsun? | Komut |
|---|---|
| Testleri çalıştırmak | `.venv\Scripts\python -m pytest` |
| Notebook'u açmak | `.venv\Scripts\jupyter lab Gray_Scott_Optimization.ipynb` |
| Grafikleri ve videoyu yeniden üretmek | `.venv\Scripts\python make_figures.py` |
| Tek bir sürümü ölçmek | `.venv\Scripts\python benchmark.py scaling numba_par` |

- **NVIDIA ekran kartı yoksa** CuPy sürümleri atlanır, CPU sürümleri çalışır.
- **cuPyNumeric ve JAX'in GPU sürümü** yalnızca Linux'ta (veya WSL2'de) çalışır. Kurulum notları `requirements.txt` dosyasının sonunda.
- Testlerde `skipped` yazması hata değildir: o sürüm bu bilgisayarda çalışmıyor demektir. NVIDIA kartlı Windows'ta beklenen sonuç `26 passed, 6 skipped`.

> **Dikkat:** `benchmark.py`, `results/` içindeki ölçümlerin üzerine yazar. Rapordaki ve sunumdaki sayılar şu anki dosyalardan geliyor. Başka bilgisayarda denediysen sonuçları commit etme, `git restore results` ile geri al.

## Değişiklik yapma

```
git pull
```

Dosyayı değiştir, kaydet, sonra:

```
git add -A
git commit -m "Rapora isimler eklendi"
git push
```

- **Word ve PowerPoint dosyalarını aynı anda iki kişi değiştirmesin.** Git bunları birleştiremez, birinin emeği gider. Başlamadan önce ekibe haber ver.
- Word veya PowerPoint dosyasını değiştirdiysen PDF'ini de yeniden kaydet.
- Bir sayıyı değiştirirsen raporda, sunumda ve `ANLATIM.md` dosyasında da aynı olduğundan emin ol.
- Push için repoya katılımcı olarak eklenmiş olman gerekir (repo sahibi: Settings > Collaborators).
- Git ilk commit'te isim ve e-posta ister. Repo herkese açıkken buraya yazdığın e-posta da görünür. GitHub'ın verdiği `noreply` adresini kullanabilirsin (GitHub > Settings > Emails).

## Sonuçlar

1080 × 1920 ızgarada bir adımın süresi:

| Sürüm | Nerede çalışıyor | Süre (ms) | NumPy'a göre |
|---|---|---|---|
| Python | CPU | 1929 | 23 kat yavaş |
| NumPy (ders kodu) | CPU | 82,6 | 1 |
| NumPy, iyileştirilmiş | CPU | 17,8 | 4,6 kat hızlı |
| Numba, 1 iş parçacığı | CPU | 1,73 | 48 kat hızlı |
| JAX | CPU | 1,48 | 56 kat hızlı |
| Numba, 6 iş parçacığı | CPU | 0,55 | 149 kat hızlı |
| Numba, 6 iş parçacığı + flush | CPU | 0,40 | 205 kat hızlı |
| cuPyNumeric | GPU | 6,47 * | 6,4 kat hızlı * |
| CuPy (ders kodu) | GPU | 1,50 | 55 kat hızlı |
| JAX | GPU | 0,121 * | 342 kat hızlı * |
| CuPy + CUDA kernel | GPU | 0,055 | 1515 kat hızlı |

\* Linux'ta (WSL2) ölçüldü ve Linux'taki NumPy süresiyle (41,4 ms) karşılaştırıldı. Diğerleri Windows ölçümü.

Bilgisayar: Intel Core i5-14500HX, 16 GB bellek, NVIDIA RTX 5060 Laptop, Windows 11, Python 3.13. Başka bilgisayarda süreler farklı çıkar.
