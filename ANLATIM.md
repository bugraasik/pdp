# Projeyi sıfırdan anlama ve hocaya anlatma rehberi

Bu dosya hocaya verilmek için değil, sunumdan önce okuyup konuyu kavramanız için.

## 1. Tek cümleyle proje

**Aynı simülasyonu farklı araçlarla yazdık ve hangisinin neden daha hızlı olduğunu ölçtük.** Sonuç hep aynı, değişen sadece süre: 1000 adım NumPy ile 85 saniye, en hızlı sürümle 0,05 saniye sürüyor.

## 2. Simülasyon ne yapıyor?

Bir tepside iki sıvı düşünün: **U** (yem) ve **V** (yemi yiyen).

- İkisi de tepside yavaşça yayılıyor, suya damlayan mürekkep gibi. Buna **difüzyon** deniyor.
- V, U ile karşılaşınca onu yiyip çoğalıyor. Buna **reaksiyon** deniyor.
- Dışarıdan sürekli U ekleniyor, V ise yavaş yavaş yok oluyor.

Bu basit kurallardan benekler çıkıyor. Benekler büyüyor, bölünüyor ve tepsiyi dolduruyor. `results/gray_scott.mp4` videosunda bunu görebilirsiniz.

**Bilgisayar bunu nasıl hesaplıyor?** Tepsiyi 1080 × 1920 kareye bölüyoruz, yaklaşık 2 milyon kare ediyor. Her karede iki sayı var: U miktarı ve V miktarı. Her adımda her kare için:

1. 8 komşusuna bakıyoruz: komşularda daha çok varsa bana gelir, bende daha çok varsa onlara gider. Bu komşuya bakma işine **stencil** deniyor.
2. Reaksiyonu hesaplıyoruz: ne kadar U yendi, ne kadar V oluştu?
3. Karenin yeni değerini yazıyoruz.

Bir adımda 2 milyon kare, 1000 adımda 2 milyar kare hesabı eder. Hız bu yüzden önemli.

## 3. Asıl fikir: mutfak örneği

Bütün projeyi bu örnekle anlatabilirsiniz. Diyelim 2 milyon tabak hazırlayacaksınız ve her tabağa yaklaşık 50 küçük işlem yapılacak.

| Sürüm | Mutfaktaki karşılığı | 1 adım |
|---|---|---|
| **Python** | Bir aşçı, her küçük işlemden önce tarifi baştan okuyor | 1929 ms |
| **NumPy** | Tarif ezberde, ama aşçı önce bütün tabaklara tuz atıyor, sonra başa dönüp hepsine biber atıyor. 2 milyon tabağın önünden yaklaşık 50 kez geçiyor | 82,6 ms |
| **NumPy (iyileştirilmiş)** | Aynı aşçı, daha az tur atıyor ve her turda yeni tepsi çıkarmak yerine eskisini kullanıyor | 17,8 ms |
| **Numba** | Aşçı bir tabağın bütün işini bitirip sonrakine geçiyor. **Tek tur** | 1,73 ms |
| **Numba (6 iş parçacığı)** | Aynı yöntem, 6 aşçı | 0,55 ms |
| **JAX (CPU)** | Siz tarifi NumPy gibi yazıyorsunuz, akıllı bir şef işlemleri kendisi birleştiriyor | 1,48 ms |
| **CuPy** | Binlerce aşçı var (GPU), ama yine tur tur çalışıyorlar | 1,50 ms |
| **cuPyNumeric** | Yine binlerce aşçı, ama her küçük iş için önce müdürden onay alınıyor. Beklemek işten uzun sürüyor | 6,5 ms * |
| **JAX (GPU)** | CPU'daki tarifin aynısı, bu kez akıllı şefin emrinde binlerce aşçı var | 0,12 ms * |
| **CuPy + CUDA kernel** | Binlerce aşçı var ve her biri tabağını tek seferde bitiriyor | 0,055 ms |

\* Bu ikisi sadece Linux'ta çalıştığı için aynı bilgisayarda WSL2 (Windows içinde Linux) ile ölçüldü. Diğerleri Windows ölçümü.

**Projenin ana mesajı:** Hız sadece güçlü donanımdan gelmiyor. Bellekten kaç kez geçtiğiniz de çok önemli. Bilgisayarda hesap yapmak ucuz, veriyi bellekten getirip götürmek pahalı.

## 4. Araçlar kısaca ne?

- **NumPy:** Python'da dizi hesabı kütüphanesi. Döngüler arka planda C ile çalışıyor.
- **Numba:** Yazdığınız Python döngüsünü makine koduna çeviriyor. Fonksiyonun başına `@njit` koymak yetiyor.
- **JAX:** Google'ın kütüphanesi. NumPy'a benzer kod yazıyorsunuz, derleyicisi (XLA) işlemleri birleştirip hızlandırıyor. Aynı kod CPU'da da GPU'da da çalışıyor.
- **CuPy:** NumPy'ın GPU'da çalışan hali. Çoğu yerde `import numpy` yerine `import cupy` yazmak yetiyor.
- **CUDA kernel:** GPU'da çalışan, elle yazılmış küçük bir C fonksiyonu. Her kare için bir kez çalışıyor.
- **cuPyNumeric:** NVIDIA'nın kütüphanesi. Aynı NumPy kodunu birden çok GPU'ya da dağıtabiliyor.

## 5. Ölçümü nasıl yaptık?

- **Doğru mu?** Her sürümün sonucunu dersteki NumPy koduyla karşılaştırdık. Karelerdeki fark en fazla 0,0001 olabilir, yoksa test başarısız sayılıyor.
- **Adil mi?** Hepsi aynı boyutla, aynı sayı türüyle (float32) ve aynı başlangıç durumundan ölçüldü.
- **Neyi ölçtük?** Sadece hesabı. Dosyaya kaydetme ve ilk derleme süresi dahil değil.
- **GPU'da dikkat ettiğimiz şey:** GPU işi alır almaz "tamam" diyor, ama iş arkada sürüyor. Bu yüzden saati durdurmadan önce işin gerçekten bitmesini bekledik.

- **İki sistemde ölçtük:** Windows ve WSL2 (Linux). GPU süreleri ikisinde neredeyse aynı. NumPy ise Linux'ta 2 kat hızlı (41 ms), bu yüzden "NumPy'dan kaç kat hızlı" sorusunun cevabı sisteme göre değişiyor.

## 6. Bizi şaşırtan dört bulgu

Sunumda en çok ilgi çekecek kısım burası.

**1. GPU'ya geçmek tek başına yetmedi.** Ders kodunu olduğu gibi GPU'ya taşıyınca 1,50 ms çıktı. CPU'daki en iyi Numba sürümü ise 0,40 ms. Binlerce aşçınız olsa bile tur tur çalışırlarsa, düzgün çalışan 6 aşçı onları geçiyor. Kernel yazınca GPU 27 kat daha hızlandı.

**2. JAX, tek satır CUDA yazmadan kernel'e yaklaştı.** Aynı JAX kodu CPU'da 1,48 ms, GPU'da 0,12 ms. Elle yazılmış kernel'den yaklaşık 2 kat yavaş, ama düz CuPy'den 12 kat hızlı. Çünkü derleyicisi işlemleri kendisi birleştiriyor.

**3. Sıfıra çok yakın sayılar CPU'yu yavaşlattı.** Beneklerden uzakta V neredeyse sıfır, ama tam sıfır değil: 0,000…001 gibi, virgülden sonra yaklaşık 38 sıfır var. İşlemci bu kadar küçük sayıları (**subnormal**) özel ve yavaş bir yoldan hesaplıyor. Bir testte adım süresi 2,9 ms'ye çıktı. "Çok küçükse sıfır say" deyince 0,10 ms oldu, sonuç ise ölçülebilir şekilde değişmedi. Grafiklerdeki "flush" bu demek.

**4. Daha çok iş parçacığı her zaman daha hızlı değil.** 6 iş parçacığı 3,9 kat hızlandırdı. 14 ve üstünde düz sürüm 1,6 kata geriledi. Bu işlemcide 6 hızlı, 8 yavaş çekirdek var ve hepsi aynı belleği paylaşıyor.

## 7. İki dakikalık anlatım metni

> "Hocam, derste verilen Gray-Scott simülasyonunu aldık ve adım adım hızlandırdık. Simülasyonda iki madde yayılıyor ve tepkimeye giriyor, sonunda bu benekler oluşuyor. 1080'e 1920'lik bir ızgarada her adımda 2 milyon hücre hesaplanıyor.
>
> Saf Python'da bir adım yaklaşık 2 saniye sürüyor. NumPy bunu 83 milisaniyeye indiriyor. Ama NumPy her işlem için bütün diziyi baştan dolaşıyor ve geçici diziler oluşturuyor. Numba'da her hücrenin işini tek geçişte bitirdik, 1,7 milisaniyeye düştü. 6 iş parçacığı ve küçük bir düzeltmeyle 0,4 milisaniye oldu.
>
> Sonra GPU'ya geçtik. Aynı NumPy kodunu CuPy ile çalıştırınca 1,5 milisaniye çıktı, yani en iyi CPU sürümümüzden yavaş. Çünkü geçici diziler hâlâ duruyordu. Tek bir CUDA kernel yazınca 0,055 milisaniyeye indi. Bu, ders kodundan yaklaşık 1500 kat hızlı. JAX ise hiç CUDA yazmadan GPU'da 0,12 milisaniyeye ulaştı.
>
> Bütün sürümlerin aynı sonucu verdiğini testlerle doğruladık. Çıkardığımız ders şu: önce bellekten geçiş sayısını azaltmak, sonra donanımı büyütmek gerekiyor."

## 8. Hocanın sorabileceği sorular

**Sonuçların doğru olduğunu nereden biliyorsunuz?**
Her sürümü dersteki kodla karşılaştıran testlerimiz var. 200 adım sonra bütün hücrelerde fark 0,0001'in altında.

**Sonuçlar neden birebir aynı değil?**
Bilgisayarda ondalıklı sayılar yuvarlanıyor. Toplama sırası değişince son basamaklar da değişebiliyor. Notebook'taki karşılaştırmada fark milyonda 2 civarında.

**Numba neden NumPy'dan hızlı, NumPy da C ile yazılmış değil mi?**
Evet, ama NumPy her işlemi ayrı ayrı yapıyor: çarp, sonuna kadar git, başa dön, topla. Numba bütün formülü tek döngüde birleştiriyor.

**CuPy neden Numba'dan yavaş kaldı?**
Her dizi işlemi GPU'da ayrı bir iş olarak başlatılıyor ve çoğu geçici dizi üretiyor. Kernel hepsini tek işte topluyor.

**cuPyNumeric neden yavaş çıktı?**
Her işlemi ayrı bir görev olarak yönetiyor ve bunun sabit bir maliyeti var. Bizim ızgaramız küçük, o yüzden zamanın çoğu yönetime gidiyor: küçük ızgarada da büyükte de yaklaşık 6 ms sürüyor. Asıl amacı işi birden çok GPU'ya dağıtmak, bizde ise tek GPU var.

**Kaç kat hızlandınız, 1500 mü 750 mi?**
İkisi de doğru. Kernel iki sistemde de 0,055 ms. NumPy Windows'ta 82,6 ms, Linux'ta 41,4 ms sürdüğü için oran Windows'ta yaklaşık 1500, Linux'ta yaklaşık 750 çıkıyor.

**Numba ve JAX'te ilk çalıştırma neden uzun?**
İlk çağrıda kod derleniyor. Bizde Numba'da yaklaşık 0,5–0,9 saniye, JAX'te 0,1–0,2 saniye sürdü. Sonraki çağrılarda bu bekleme yok, o yüzden ayrı ölçtük.

**Neden float32 kullandınız?**
Ders kodu öyleydi. Ayrıca float64'ün yarısı kadar yer kaplıyor, yani bellekten yarısı kadar veri taşınıyor.

**Hangisini önerirsiniz?**
CPU'da az emekle çok hız için Numba. NVIDIA GPU ve Linux varsa JAX, çünkü CUDA bilmek gerekmiyor. En yüksek hız için CUDA kernel. 2160 × 3840'ta kernel, en iyi CPU sürümünden 12 kat hızlı.

**Projenin sınırları ne?**
Tek bir dizüstü bilgisayarda ölçtük, başka makinede sıralama değişebilir. Numba ve CUDA sürümlerinde stencil koda gömülü, ders kodu ise herhangi bir 3 × 3 stencil alabiliyor.

## 9. Hangi dosya ne işe yarıyor?

| Dosya | İçinde ne var? |
|---|---|
| `teslim/` | Hocaya verilecek rapor (Word, PDF) ve sunum (PowerPoint, PDF) |
| `Gray_Scott_Optimization.ipynb` | Hocaya gösterilecek ana notebook: kodlar, süreler, grafikler |
| `gray_scott.py` | Bütün sürümlerin kodu |
| `benchmark.py` | Süre ölçümleri |
| `tests/` | "Hepsi aynı sonucu veriyor mu?" testleri |
| `make_figures.py` | Grafikleri ve videoyu üretiyor |
| `ders_kodu/` | Derste verilen orijinal notebook; testler bununla karşılaştırıyor |
| `results/`, `figures/` | Ölçüm sonuçları, video, grafikler |

## 10. Sadece beş şey aklınızda kalacaksa

1. Aynı simülasyon, aynı sonuç, farklı hız.
2. Hesap ucuz, belleğe gidip gelmek pahalı.
3. Numba: her hücreyi tek geçişte bitirdiği için hızlı.
4. GPU'ya geçmek tek başına yetmiyor. İşlemleri tek geçişte birleştirmek gerekiyor: ya elle (CUDA kernel) ya da derleyiciyle (JAX).
5. 85 saniyelik iş CPU'da 0,46 saniyeye, GPU'da 0,05 saniyeye indi.
