<p align="center"><img src="assets/edge0-release/hero.png" alt="Edge0" width="100%"></p>

<h1 align="center">Edge0</h1>

<p align="center">Açık kaynaklı akışlı MoE çıkarım çerçevesi</p>

<br>

<p align="center">Büyük düşün. Burada çalıştır.<br>Seyrek. Tasarım gereği.</p>

<br>

<p align="center">macOS · iOS · Android · Linux · Windows<br>Her Edge0 modeli için tek program</p>

<p align="center"><sub>Proje</sub><br>
<img src="assets/edge0-release/badge-group-divider.svg" alt="" width="540" height="16"><br>
<a href="https://arxiv.org/abs/2609.18063"><img src="assets/edge0-release/badges/arxiv-badge.svg" alt="arXiv / 2609.18063" height="18"></a> <a href="https://github.com/Edge0-AI/Edge0"><img src="assets/edge0-release/badges/github-badge.svg" alt="GitHub / Edge0-AI/Edge0" height="18"></a> <a href="https://edge0.ai/discord"><img src="assets/edge0-release/badges/discord-badge.svg" alt="Discord / Join us" height="18"></a> <a href="LICENSE"><img src="assets/edge0-release/badges/license-badge.svg" alt="License / Apache 2.0" height="18"></a> <a href="https://github.com/Edge0-AI/Edge0/releases"><img src="assets/edge0-release/badges/releases-badge.svg" alt="Windows · macOS / Download" height="18"></a>
</p>

<p align="center"><sub>Son sürüm</sub><br>
<img src="assets/edge0-release/badge-group-divider.svg" alt="" width="540" height="16"><br>
<a href="https://huggingface.co/Edge0/Edge0-145B-q3k"><img src="assets/edge0-release/badges/Edge0-145B-q3k-badge.svg" alt="Edge0 / 145B-Q3_K" height="18"></a> <a href="https://huggingface.co/Edge0/Edge0-145B-NVFP4"><img src="assets/edge0-release/badges/Edge0-145B-NVFP4-badge.svg" alt="Edge0 / 145B-NVFP4" height="18"></a> <a href="https://huggingface.co/Edge0/Edge0-120B-q3k"><img src="assets/edge0-release/badges/Edge0-120B-q3k-badge.svg" alt="Edge0 / 120B-Q3_K" height="18"></a> <a href="https://huggingface.co/Edge0/Edge0-120B-NVFP4"><img src="assets/edge0-release/badges/Edge0-120B-NVFP4-badge.svg" alt="Edge0 / 120B-NVFP4" height="18"></a>
</p>

<p align="center"><sub>Eski sürüm</sub><br>
<img src="assets/edge0-release/badge-group-divider.svg" alt="" width="540" height="16"><br>
<a href="https://huggingface.co/Edge0/Edge0-35B-A3B-preview"><img src="assets/edge0-release/badges/Edge0-35B-A3B-preview-hf-badge.svg" alt="Hugging Face / Edge0-35B-A3B-preview" height="18"></a> <a href="https://huggingface.co/Edge0/Edge0-8B-A1B-preview"><img src="assets/edge0-release/badges/Edge0-8B-A1B-preview-hf-badge.svg" alt="Hugging Face / Edge0-8B-A1B-preview" height="18"></a> <a href="https://www.modelscope.cn/models/Edge0/Edge0-35B-A3B-preview"><img src="assets/edge0-release/badges/Edge0-35B-A3B-preview-modelscope-badge.svg" alt="ModelScope / Edge0-35B-A3B-preview" height="18"></a> <a href="https://www.modelscope.cn/models/Edge0/Edge0-8B-A1B-preview"><img src="assets/edge0-release/badges/Edge0-8B-A1B-preview-modelscope-badge.svg" alt="ModelScope / Edge0-8B-A1B-preview" height="18"></a>
</p>

<p align="center"><a href="README.md">English</a> · <a href="README_zh.md">中文</a> · <a href="README_ja.md">日本語</a> · <a href="README_es.md">Español</a> · <a href="README_fr.md">Français</a> · <a href="README_ko.md">한국어</a> · Türkçe</p>

<p align="center"><a href="#haberler">Haberler</a> · <a href="#hakkında">Hakkında</a> · <a href="#modeller">Modeller</a> · <a href="#kalite">Kalite</a> · <a href="#benchmark">Benchmark</a> · <a href="#başlarken">Başlarken</a></p>

<p align="center"><a href="https://edge0.ai/">Edge0 web sitesi</a></p>

<br>

## Haberler

<p><a href="docs/models/edge0-145b.md"><img src="assets/edge0-release/news/news-2026-11-13.svg" alt="13 Kasım 2026 · 145B ve 120B modelleri · Tek bir NVIDIA GPU için latent MoE modelleri, Q3_K ve NVFP4 biçiminde." width="527"></a></p>

<p><a href="edge0-infer/README.md"><img src="assets/edge0-release/news/news-2026-11-04.svg" alt="4 Kasım 2026 · Birleşik çıkarım motoru · Ortak C++ API, yerel sunucu ve sohbet örnekleri sunan GGML tabanlı bir motor." width="527"></a></p>

<p><a href="https://github.com/Edge0-AI/Edge0/tree/pre-edge0-infer"><img src="assets/edge0-release/news/news-2026-09-30.svg" alt="30 Eylül 2026 · Dört platform için motorlar · iOS, macOS, Android ve Windows motorları; pre-edge0-infer etiketinde arşivlendi." width="527"></a></p>

<details open>
<summary>Diğer güncellemeler</summary>

<p><a href="https://arxiv.org/abs/2609.18063"><img src="assets/edge0-release/news/news-2026-09-16.svg" alt="16 Eylül 2026 · 35B teknik raporu · Eğitilmiş yönlendirme tahminiyle 35B MoE modellerini SSD üzerinden sunma." width="527"></a></p>

<p><a href="https://huggingface.co/Edge0/Edge0-35B-A3B-preview"><img src="assets/edge0-release/news/news-2026-09-08.svg" alt="8 Eylül 2026 · İlk açık kaynak sürüm · edge0 çerçevesi ile 35B / 8B önizleme modelleri Hugging Face ve ModelScope üzerinde." width="527"></a></p>

<details>
<summary>Tam sürüm notları</summary>

- **[2026-11-13]** **`edge0-145b`** ve **`edge0-120b`** yayımlandı: Qwen3.8-Flash-Next türevi latent uzman karışımı modelleri; Linux veya Windows üzerinde tek bir NVIDIA GPU için. Bu modeller, `edge0-infer serve` ve `edge0-infer chat` tarafından başlatılan [edge0-strata](edge0-strata/EDGE0.md) üzerinde çalışır; [model sayfasına](docs/models/edge0-145b.md) bakın. Hugging Face üzerindeki ağırlıklar: [`Edge0-145B-q3k`](https://huggingface.co/Edge0/Edge0-145B-q3k) · [`Edge0-145B-NVFP4`](https://huggingface.co/Edge0/Edge0-145B-NVFP4) · [`Edge0-120B-q3k`](https://huggingface.co/Edge0/Edge0-120B-q3k) · [`Edge0-120B-NVFP4`](https://huggingface.co/Edge0/Edge0-120B-NVFP4).
- **[2026-11-04]** **Birleşik çıkarım motoru [`edge0-infer`](edge0-infer/README.md)** yayımlandı: [GGML](https://github.com/ggml-org/ggml) üzerine kurulu tek bir motor ve tek bir yerel C++ API, aynı modeli macOS, iOS, Android ve Windows üzerinde çalıştırır; CLI, OpenAI uyumlu yerel sunucu ile masaüstü, Android ve iOS için sohbet uygulaması örnekleri sunar. İlk sürüm `edge0-35b` modelini destekler; `edge0-8b` sonraki bir sürümde gelecek. Python çerçevesinin ve platforma özel motorların yerini alır; önceki kod [`pre-edge0-infer`](https://github.com/Edge0-AI/Edge0/tree/pre-edge0-infer) etiketinde tutulur.
- **[2026-09-30]** **Dört platform için edge0 çıkarım motorları — iOS, macOS, Android ve Windows** yayımlandı (kaynak kod [`pre-edge0-infer`](https://github.com/Edge0-AI/Edge0/tree/pre-edge0-infer) etiketinde).
- **[2026-09-16]** Teknik raporumuz arXiv üzerinde: [The Other Half of the Memory Wall: Serving 35B MoEs from SSD with Trained Routing Prediction](https://arxiv.org/abs/2609.18063).
- **[2026-09-08]** **edge0** ilk kez açık kaynak olarak yayımlandı; iki model katmanı — [`Edge0-35B-A3B-preview`](https://huggingface.co/Edge0/Edge0-35B-A3B-preview) ve [`Edge0-8B-A1B-preview`](https://huggingface.co/Edge0/Edge0-8B-A1B-preview) — Hugging Face ve ModelScope üzerinde yer aldı.

</details>

</details>

<details open>
<summary><h2>Önceki sürüm</h2></summary>

→ [35B / 8B sürüm kılavuzu](docs/legacy-models.md) — model indirmeleri, mimari, benchmarklar, desteklenen platformlar ve kurulum yönergeleri.

</details>

## Hakkında

<p>Edge0, büyük seyrek modelleri tüketici donanımında çalıştırmak için açık kaynaklı bir akışlı MoE çıkarım çerçevesidir.</p>

Komut satırı, yerel bir API sunucusu veya Edge0 Chat uygulaması üzerinden kullanın.

Son sürüm, 145B ve 120B latent-MoE modellerini tek bir NVIDIA GPU veya Apple Silicon Mac üzerinde çalıştırır.

Her iki model de yerel olarak 4 bit eğitilmiştir ve yerel ajan iş yükleri için Q3_K ile NVFP4 biçiminde sunulur.

[`edge0-infer`](edge0-infer/README.md) ortak `serve` ve `chat` komutlarını sağlar ve motoru model klasörüne göre seçer. En yeni modeller, Strata çatallaması olan [edge0-strata](edge0-strata/EDGE0.md) üzerinde çalışır; önceki 35B sürümü [GGML tabanlı yerel motor](docs/legacy-models.md#native-engine-design) üzerinde çalışır.

### Platformlar

Destek, modele ve motoruna bağlıdır.

| Platform | `edge0-145b`, `edge0-120b` (edge0-strata) | `edge0-35b` (yerel motor) |
| --- | --- | --- |
| **Linux** | NVIDIA GPU (CUDA 13) | CPU |
| **Windows** | NVIDIA GPU (CUDA 13) | CPU, Vulkan |
| **macOS** (Apple Silicon) | Metal | Metal, CPU |
| **iOS** | — | Metal |
| **Android** | — | CPU |

Son sürüm için [145B / 120B kurulumunu](#başlarken) kullanın. [Önceki sürüm kılavuzu](docs/legacy-models.md#platforms) yerel arka uçları, platforma özel derlemeleri ve sohbet örneklerini kapsar. 8B checkpoint mevcuttur; yerel motor desteği planlanmaktadır.

## Modeller

<p>145B / 120B, Qwen3.8-Flash-Next türevi olan ve yerel olarak 4 bit eğitilen güncel latent-MoE serisidir.</p>

edge0-strata üzerinde `edge0-infer serve` ve `edge0-infer chat` aracılığıyla çalışırlar; Linux veya Windows üzerinde NVIDIA GPU ve CUDA 13 ile ya da macOS üzerinde Apple Silicon Metal ile.

**145B Q3_K · RTX 5090 D 24 GB:** 121.2 tok/s ajan decode · 3554.9 tok/s 16K prefill.

| Katman | Yayımlanan checkpoint | Çıkarım profili | Motor |
|---|---|---|---|
| [`edge0-145b`](docs/models/edge0-145b.md) | [`Edge0/Edge0-145B-q3k`](https://huggingface.co/Edge0/Edge0-145B-q3k) · [NVFP4](https://huggingface.co/Edge0/Edge0-145B-NVFP4) | Q3_K veya NVFP4 latent uzmanlar (1792), 48 katman, 512 uzman, K=10 | edge0-strata ✅ (Linux veya Windows, NVIDIA GPU; macOS Apple Silicon, Metal) |
| [`edge0-120b`](docs/models/edge0-145b.md) | [`Edge0/Edge0-120B-q3k`](https://huggingface.co/Edge0/Edge0-120B-q3k) · [NVFP4](https://huggingface.co/Edge0/Edge0-120B-NVFP4) | Q3_K veya NVFP4 latent uzmanlar (1280), 48 katman, 512 uzman, K=10 | edge0-strata ✅ (Linux veya Windows, NVIDIA GPU; macOS Apple Silicon, Metal) |

<details open>
<summary><h3>Modele genel bakış · 145B Q3_K</h3></summary>

Q3_K · RTX 5090 D 24 GB. Prefill, 16K token girdi kullanır. Kalite puanları model düzeyindeki sonuçlardır.

<a href="assets/edge0-release/model-overview-145B-q3k.svg"><img src="assets/edge0-release/model-overview-145B-q3k.svg" alt="Edge0-145B Q3_K: mimari, kalite, 121.2 tok/s ajan decode, 3554.9 tok/s prefill ve derlemeye göre ağırlıklar" width="1600"></a>

</details>

## Kalite

### 145B / 120B

Altı benchmark, altı model. Yüksek olan daha iyidir. Puanlar modele göre bildirilir; Q3_K ve NVFP4 ayrı değerlendirmeler olarak verilmez.

<a href="assets/edge0-release/quality-overview.svg"><img src="assets/edge0-release/quality-overview.svg" alt="DeepSWE 1.1, Terminal-Bench 2.1, HLE, GPQA-Diamond, IFBench ve AA-LCR üzerinde altı modelli karşılaştırma; 0–100 ölçeği, eksik değerler işaretli" width="1400"></a>

[Kopyalanabilir puanlar ve tüm model adları](docs/models/edge0-145b.md#quality)

<details>
<summary>Kopyalanabilir puanlar · altı modelin tümü</summary>

Kalın değerler her sütundaki en iyi puanı gösterir.

| Model | deepswe 1.1 | terminal-bench 2.1 | AA-LCR | IFBench | GPQA-Diamond | HLE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Edge0-145B** | **64.6** | **86.5** | 79.3 | 80.6 | 90.4 | 35.4 |
| **Edge0-120B** | 51.3 | 75.3 | 81.0 | 79.3 | 87.4 | 31.0 |
| DeepSeek-V4-Flash-0731 | 54.4 | 82.7 | 79.7 | 79.2 | 90.8 | 33.8 |
| Qwen3.8-Flash-Next | 58.7 | 83.3 | 79.1 | **81.3** | **91.7** | 35.9 |
| Qwen3.8-27B | 42.2 | 73.0 | **82.0** | 79.5 | 89.2 | 30.8 |
| Claude-Opus-4.6 (Max) | / | 78.2 | 78.0 | 62.5 | 91.3 | **40.0** |

</details>

<a name="speed"></a>

## Benchmark

### 145B / 120B

Tüm verim rakamları tok/s cinsindendir. Öne çıkan değer **145B Q3_K** içindir; RTX 5090 D 24 GB üzerinde.

<details open>
<summary>145B hız tablosu · tüm makineler ve derlemeler</summary>

Vurgulanan satırlar Q3_K gösterir. Tabloya tıklayarak tam boyutta görüntüleyin.

<a href="assets/edge0-release/speed-145B.svg"><img src="assets/edge0-release/speed-145B.svg" alt="Sekiz satırlık eksiksiz Edge0-145B hız tablosu: 4K ve 16K prefill, sohbet ve ajan decode, ölçülen tüm makineler ve derlemeler" width="1400"></a>

<details>
<summary>Kopyalanabilir 145B hız verileri</summary>

| Makine | Derleme | 4K prefill | 16K prefill | Sohbet decode | Ajan decode |
|---|---|---:|---:|---:|---:|
| RTX 5090 D 24 GB | Q3_K | 2169.9 | 3554.9 | 99.7 | **121.2** |
| RTX 5090 D 24 GB | NVFP4 | 1839.6 | 3165.7 | 79.6 | 98.3 |
| RTX 4090 24 GB | Q3_K | 2042.0 | 3179.4 | 69.9 | 91.7 |
| RTX 3090 24 GB (topluluk ölçümü) | Q3_K | 1195.5 | 1481.2 | 48.6 | 52.8 |
| RTX Spark N1X 60 GiB | Q3_K | 674.0 | 770.3 | 37.7 | 36.7 |
| RTX Spark N1X 60 GiB | NVFP4 | 821.2 | 922.4 | 40.1 | 46.0 |
| Apple M2 Ultra (Metal) | Q3_K | 755.6 | 800.3 | 60.9 | 57.0 |
| 16 GiB VRAM + 20 GiB RAM | Q3_K | 249 | 335 | 36.8 | 44.9 |

</details>

</details>

<details>
<summary>145B ölçüm koşulları · kısıtlı bütçe ve bellek yerleşimi</summary>

`16 GiB VRAM + 20 GiB RAM` satırları farklı bir kart değil, aynı RTX 5090 D 24 GB kartıdır. VRAM `--vram-reserve-mib 8192` ile sınırlanır; sistem RAM ise bir cgroup ile (`MemoryMax=20G`, takas yok). Yerleşim açıkken aynı kart **Q3_K** ağırlıklarını (40.81 GiB)
23.14 GiB VRAM + 31.28 GiB RAM olarak, **NVFP4** ağırlıklarını (47.79 GiB) ise 23.25 GiB VRAM + 38.27 GiB RAM olarak tutar — uzman kümeleri ayrıktır,
hiçbir şey iki kez sayılmaz.

Bellek tasarrufu seçenekleri için [Kullanım ve sorun giderme](#usage-help) bölümüne bakın.

16 GiB VRAM + 20 GiB RAM bütçesi bir test sınırıdır, asgari sistem gereksinimi değildir. Apple M2 Ultra satırı bir Metal ölçümüdür.

`RTX 3090 24 GB (topluluk ölçümü)` satırı, RTX 3090 24 GB üzerinde Edge0 v0.2.0 (`3203c39`) ve stok `edge0-infer serve` varsayılanlarıyla ölçülmüş bir topluluk sonucudur. Kaynak: [MAJOR//minor, CUDA Recipes 006](https://majorminor.xyz/research/cuda-recipes-006) ve [ham sonuçlar](https://github.com/majorminorlabs/cuda-recipes/tree/main/006-edge0-145b).

</details>

<details open>
<summary>120B hız tablosu · tüm makineler ve derlemeler</summary>

<a href="assets/edge0-release/speed-120B.svg"><img src="assets/edge0-release/speed-120B.svg" alt="Sekiz satırlık eksiksiz Edge0-120B hız tablosu" width="1400"></a>

<details>
<summary>Kopyalanabilir 120B hız verileri</summary>

| Makine | Derleme | 4K prefill | 16K prefill | Sohbet decode | Ajan decode |
|---|---|---:|---:|---:|---:|
| RTX 5090 D 24 GB | Q3_K | 3236.7 | 4576.5 | 130.2 | **144.6** |
| RTX 5090 D 24 GB | NVFP4 | 2668.5 | 4357.1 | 124.9 | 135.5 |
| RTX 4090 24 GB | Q3_K | 2637.5 | 3551.1 | 95.0 | 104.9 |
| RTX Spark N1X 60 GiB | Q3_K | 987.0 | 1081.7 | 47.2 | 68.4 |
| RTX Spark N1X 60 GiB | NVFP4 | 996.4 | 1066.9 | 45.1 | 68.9 |
| Apple M2 Ultra (Metal) | Q3_K | 867.6 | 908.7 | 60.4 | 63.0 |
| 16 GiB VRAM + 20 GiB RAM | Q3_K | 430 | 778 | 62.4 | 73.3 |
| 16 GiB VRAM + 20 GiB RAM | NVFP4 | 361.1 | 619.7 | 51.3 | 59.9 |

</details>

`16 GiB VRAM + 20 GiB RAM` satırları yine RTX 5090 D 24 GB kartıdır; cgroup ile 16 GiB VRAM ve
20 GiB sistem RAM bütçesine kısıtlanmıştır — farklı bir kart değildir. Yerleşim açıkken aynı kart **Q3_K** ağırlıklarını (27.98 GiB)
22.93 GiB VRAM + 18.40 GiB RAM olarak, **NVFP4** ağırlıklarını (32.96 GiB) ise 23.02 GiB VRAM + 23.40 GiB RAM olarak tutar — uzman kümeleri ayrıktır,
hiçbir şey iki kez sayılmaz.

Bu yerleşim okumaları uzman yerleşimi açıkken, `--no-prefill-borrow`, conv cache = 0 ve kv-resident = 0 ile alınmıştır. Konak RAM `RssAnon + RssShmem` olarak ölçülür. Bunlar tek çalıştırma okumalarıdır, asgari sistem gereksinimi değildir. Bellek tasarrufu seçenekleri için [Kullanım ve sorun giderme](#usage-help) bölümüne bakın.

</details>

<details open>
<summary><h2>Uygulamada</h2></summary>

<p align="center"><a href="assets/edge0-release/showcase.mp4"><img src="assets/edge0-release/showcase-poster.svg" alt="2 dakika 1 saniyelik Edge0-145B tanıtımını oynat" width="480"></a></p>

<p align="center">Edge0-145B ile kaydedildi · <a href="assets/edge0-release/showcase.mp4">Videoyu aç ↗</a></p>

<details>
<summary>Beş gösterim · bölüm kılavuzu</summary>

| Zaman | Gösterim |
| --- | --- |
| 0:00 | Yerel Sohbet ve Kodlama |
| 0:36 | Video Prodüksiyonu |
| 0:58 | 3D Manhattan |
| 1:19 | Katedral Dünya İnşası |
| 1:38 | PCB Tasarımı |

[Bölüm işaretleri (VTT)](assets/edge0-release/showcase-chapters.vtt)

</details>

</details>

## Mimari

Latent MoE, dikkati tam genişlikte tutarken uzman girdilerini sıkıştırır. 145B modeli 1792 latent genişlik kullanır; 120B modeli 1280 kullanır. Her iki model de her tokeni 10 uzmana yönlendirir (512 uzman arasından); buna bir paylaşılan uzman eşlik eder.

<details open>
<summary>Mimari ayrıntıları · diyagram ve yapılandırma</summary>

<a href="assets/edge0-release/arch-145B.svg"><img src="assets/edge0-release/arch-145B.svg" alt="Edge0-145B mimarisi ve uzman yönlendirmesi" width="1760"></a>

[Tam yapılandırma, yönlendirme ve her iki model profili](docs/models/edge0-145b.md#model-profile).

</details>

<a name="quick-start"></a>

## Başlarken

### 145B / 120B · edge0-strata

Her model klasörü (Q3_K veya NVFP4, Edge0-145B veya Edge0-120B) komut satırından veya Edge0 Chat masaüstü uygulamasından `edge0-infer` üzerinden çalışır. Klasörü olduğu gibi bırakın:
`edge0-infer` modeli, `model.json` içindeki `model_name` ile tanır.

145B ve 120B için `serve` veya `chat` kullanın; `run` yerel motora aittir.

<details>
<summary>Platform ve belge notları</summary>

Derleme yönergeleri, Linux veya Windows üzerinde CUDA 13 kullanan NVIDIA GPU'ları (x64 veya ARM64) ve Apple Silicon macOS üzerinde Metal'i kapsar.

</details>

<details>
<summary>Derleme ve komut satırı yönergeleri</summary>

**1. Derleyin.** Depoyu klonlayın, ardından iki parçayı derleyin. Aşağıdaki başlatma komutlarını `edge0-infer/` içinden çalıştırın:

```bash
git clone https://github.com/Edge0-AI/Edge0.git edge0
```

- **edge0-strata**, motor: [edge0-strata/EDGE0.md](edge0-strata/EDGE0.md) içindeki "Build (Linux, NVIDIA)", "Build (Windows, NVIDIA)" veya "Build (macOS, Apple Silicon)" bölümünü izleyin.
- **edge0-infer**: [edge0-infer/docs/getting-started.md](edge0-infer/docs/getting-started.md) içindeki "Build" (Linux) veya "Windows" bölümünü izleyin.

**2. Komut satırından çalıştırın.** Birden fazla modeli tutan klasörü değil, `Edge0-145B-q3k` gibi tek bir model klasörünü verin.
Windows üzerinde program `build\windows\bin\edge0-infer.exe` dosyasıdır.

```bash
build/cpu/bin/edge0-infer serve --model /path/to/Edge0-145B-q3k
```

Ağırlıklar yüklendikten sonra `Listening: http://127.0.0.1:8000 model=<name>` yazdırır; burada `<name>` değeri `edge0_145b` olur
ve ardından OpenAI ile Anthropic uyumlu uç noktaları sunar:

```bash
curl localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{"model":"edge0_145b","messages":[{"role":"user","content":"hi"}],"max_tokens":64}'
```

`edge0-infer chat --model /path/to/Edge0-145B-q3k` bunun yerine etkileşimli bir oturum açar. Diğer seçenekler:
[edge0-infer/docs/edge0-145b.md](edge0-infer/docs/edge0-145b.md).

</details>

<details>
<summary>İki GPU · ikinci kartın uzman katmanı</summary>

İkinci bir NVIDIA kart, ilk kartın VRAM'ine sığmayan uzmanları tutar ve decode her iki uzman biçimi için de bu kartı kullanır.
Kartların NVLink veya P2P bağlantısına ihtiyacı yoktur.

`edge0-infer` motoru tek kartta çalıştırır (`--device` tek karttır); bu yüzden iki kart için motoru,
`serve/server.py --config` tarafından okunan yapılandırmayla başlatın (içinde `exe`, `args`, `cwd`, `env` bulunur):

- `"gpu": [0, 1]` ayarlayın — motorun 0. aygıtı birinci kart, 1. aygıtı ikinci karttır;
- `"args"` değerine şunu ekleyin: `"--peer-device", "1", "--peer-reserve-mib", "1024", "--peer-slots", "0"`.

```bash
cd /path/to/Edge0-145B-q3k
/path/to/edge0-strata/.venv/bin/python /path/to/edge0-strata/serve/server.py \
  --engine strata --config ./model-two-gpus.json
```

Başlangıç günlüğü ikinci kartın katmanını yazdırır (`peer GPU 1: … experts, … GiB`) ve sunucu
tek karttakiyle aynı uç noktaları sunar. `--peer-device`, `--layer-split` veya
`--expert-cache-device1..3` ile birlikte kullanılamaz. Daha fazlası: [İki GPU](edge0-strata/EDGE0.md#two-gpus-linux-nvidia).

</details>

<details>
<summary>Masaüstü uygulaması · Windows · macOS</summary>

⬇️ **İndirin:** **[GitHub Releases](https://github.com/Edge0-AI/Edge0/releases)**

Windows veya macOS (Apple Silicon) üzerinde **Edge0 Chat** uygulamasını açın. **Models** altında Hugging Face veya ModelScope üzerinden bir model indirin ya da `Edge0-145B-q3k` gibi elinizde olan bir model klasörünü ekleyin, ardından modeli yerelde çalıştırmak için yükleyin. macOS üzerinde uygulama dört klasörün tümünü sunar ve bunları Metal üzerinde çalıştırır; NVFP4 klasörleri uzman havuzunun tamamını birleşik bellekte tutar. Uygulamayı kaynaktan derlemek için [Edge0 Chat](edge0-infer/examples/desktop/README.md) kılavuzunu izleyin.

</details>

<details>
<summary>Görüntüler · görü</summary>

Model klasöründeki `mmproj-BF16.gguf` görü kodlayıcısıdır. Bunu modelin `model.json` dosyasına, `args` yanına ekleyin:

```json
"vision": {"exe": "/path/to/strata-vision", "mmproj": "./mmproj-BF16.gguf",
           "model": "./model-skeleton.gguf", "gpu": false}
```

ve `"args"` içine `--vision` ekleyin. `strata-vision`, `setup.py --setup --vision yes` komutunun getirdiği motor arşiviyle birlikte gelir.
Kaynağı bu depoda da bulunur, `edge0-strata/tools/vision/` altında: ana derlemenin derlemediği ayrı bir CMake projesidir ve motorun sabitlenmiş işlemesindeki bir llama.cpp kopyasına karşı derlenir (`third_party/llama.cpp` depoya gömülü değildir; ana CMake'in onu getirdiği bir ağaçta `build/_deps/strata_llamacpp-src` altında bir kopya bulunur):

```sh
cmake -S edge0-strata/tools/vision -B build-vision -DLLAMA_DIR=/path/to/llama.cpp
cmake --build build-vision --target strata-vision
```

Günlük ardından `images on` yazar; sohbette `/image` ile bir resim gönderin veya OpenAI API üzerinden bir `image_url` parçası iletin.

</details>

<a name="memory-update"></a>
<a name="deployment-qa"></a>
<a name="memory-deployment"></a>
<a name="usage-help"></a>

## Kullanım ve sorun giderme

145B / 120B · Bellek seçenekleri

<details>
<summary><a name="low-memory"></a>Düşük RAM · SSD'ye aktarma</summary>

- **SSD kipi:** `--mmap-experts` — önbellekte olmayan uzmanları gerektiğinde SSD'den okur.
- **Düşük bellek argümanları:**

```bash
--resident-budget-gib 20 --expert-profile expert-profile.bin
```

Uzman önbelleği için konak RAM'de en fazla **20 GiB**; önbellekte olmayan uzmanlar gerektiğinde SSD'den okunur. `--mmap-experts` ile ayrık GPU/RAM önbelleklerini otomatik olarak içerir.

**Gerekli:** statik bir uzman profili. `expert-profile.bin` değerini kendi profil yolunuzla değiştirin.

</details>
<details>
<summary><a name="ram-budget"></a>RAM bütçesi · 20 GiB'nin kapsadığı alan</summary>

- **Uzman önbelleği:** `--resident-budget-gib 20` konak RAM uzman önbelleğini **20 GiB** ile sınırlar; kullanılabilir belleğe sığması için daha da düşürülebilir.
- **Toplam RAM:** uzman önbelleği + diğer çalışma zamanı ayırmaları. Bu bayrak toplam süreç RAM sınırını **belirlemez**.
- **Benchmark sınırı:** 20 GiB toplam RAM test bütçesi ayrı bir ölçüm koşuludur.

</details>
<details>
<summary><a name="expert-residency"></a>GPU / RAM · yinelenen uzmanlardan kaçının</summary>

- **Etkinleştirme:** statik bir `--expert-profile` ile `--resident-experts` veya `--resident-budget-gib N`.
- **Etki:** VRAM'de önbelleğe alınan uzmanların RAM'de yinelenen bir kopyaya ihtiyacı yoktur. SSD yüklemesiyle uyumludur.
- **Varsayılan:** kapalı, hız önceliklidir.
- **Otomatik etkinleşenler:** `--mmap-experts`, `--resident-cpu-experts`, `--resident-pin`.

</details>

### Kapasite denetimleri · VRAM ve konak RAM

Bunlar paketin `model.json` dosyasında yer alır (bayraklar için `args`, ortam değişkenleri için `env`); bu yüzden oradaki bir değişiklik
modelin her başlatılışına uygulanır.

| Bayrak | Anlamı | Varsayılan |
|---|---|---|
| `--vram-reserve-mib N` | Masaüstü, sürücü ve diğer süreçler için boş bırakılan VRAM; motor önbelleklerini kalan alana göre boyutlandırır. | `700` |
| `--expert-cache N\|auto` | VRAM'de tutulan uzman yuvaları. `auto` sayıyı, sabit ayak izinden (izdüşümler, MTP taslağı, doğrulama tamponları, D/U aygıt tamponları) sonra kalan boş VRAM'den türetir. | `0` |
| `--kv-resident N` | QSA katmanı başına VRAM'de tutulan KV hücreleri; geri kalanı sabitlenmiş konak RAM'den akar ve uzmanlar için VRAM açar. | `0` |
| `--spec N` | MTP taslakçısının doğrulama penceresi: her denetimde önerilen token sayısı. Daha büyük pencere daha büyük doğrulama tamponları ister (yaklaşık 180 MiB, 4 değerinde) ve her pencerenin katman başına sabit bir maliyeti olduğunda kazanç sağlar. MTP katmanı yoksa spekülasyon yoktur. | `4` |
| `--resident-budget-gib N` | Konak RAM uzman önbelleğinin üst sınırı. Yalnızca VRAM önbelleğinin **tutmadığı** uzmanları tutar; bu yüzden iki küme ayrıktır ve değer, kullanılabilir RAM eksi pay kadar kırpılır. Statik bir `--expert-profile` gerekir. | `0` |
| `--mmap-experts` | Uzmanları sabitlemek yerine paket dosyası üzerinden gerektiğinde okur; böylece RAM'de hiçbir şey yerleşik kalmaz. | kapalı |

## Belgeler

**Son sürüm · 145B / 120B**

- [Modeller, ölçümler ve mimari](docs/models/edge0-145b.md)
- [edge0-strata · derleme ve başlatma sözleşmesi](edge0-strata/EDGE0.md)
- edge0-infer model kılavuzları: [145B](edge0-infer/docs/edge0-145b.md) / [120B](edge0-infer/docs/edge0-120b.md)

**Çerçeve**

- [edge0-infer](edge0-infer/README.md) · komut satırı, yerel sunucu ve sohbet uygulamaları
- [Yerel sunucu](edge0-infer/docs/local-server.md) / [Test](edge0-infer/docs/testing.md)
- [Model varlık araçları ve model ekleme](edge0-infer/tools/assets/README.md)

<details>
<summary>Önceki sürüm · modeller ve yerel motor belgeleri</summary>

- [35B / 8B sürüm kılavuzu](docs/legacy-models.md)
- [MoE yönlendirmesi ve uzmanlar](docs/moe.md) / [prerouter](docs/prerouter.md)
- Model başvuruları: [edge0-35b](docs/models/edge0-35b.md) / [edge0-8b](docs/models/edge0-8b.md)
- [Başlarken](edge0-infer/docs/getting-started.md): desteklenen platformlarda yerel derleme, model varlıkları, çalıştırma, sohbet ve sunum
- [Yapılandırma](edge0-infer/docs/configuration.md) / [Yerel API](edge0-infer/docs/native-api.md)
- [Mimari](edge0-infer/docs/architecture.md) / [Yerel motor tasarımı](edge0-infer/docs/architecture.md#native-engine) / [Bilinen sınırlamalar](edge0-infer/docs/limitations.md)
- [Benchmark](edge0-infer/docs/benchmarking.md)
- Teknik rapor: [The Other Half of the Memory Wall](https://arxiv.org/abs/2609.18063) ([PDF](paper/main.pdf))

</details>

## Yol haritası

<details>
<summary>Q4 2026 · mimari ve çıkarım</summary>

**Modeller ve algoritmalar**

Q4 iki cephede çalışır: yeni nesil bir mimariyi çerçeveye
getirmek ve latent akıl yürütmeyi yalnızca aritmetik bir kazanç değil,
gerçek bir gecikme tasarrufuna dönüştürmek.

- **Yeni nesil mimari desteği (Qwen3.8-Flash sınıfı)** — hibrit
  doğrusal dikkati (GDN + QSA), kapılı çok dallı artığı ve N-gram
  gömme topolojilerini edge0 üzerinde çalıştırmak. Bu tasarımlar SSD akışlı aktarıma
  doğal olarak uyar: O(1) durumlu dikkat, uzun düşünmenin
  bir KV-cache sorununa dönüşmesini önler ve yalnızca arama yapılan N-gram tabloları gerektiğinde akar. Hedef:
  katmanın tek bir aygıtta çalışması ve fp16 tabana kabul edilebilir
  bir farkla benchmark vermesi.
- **Latent düşünme + toplu uzman ön tahmini** — latent
  akıl yürütmeyi yalnızca aritmetik değil, bir *gecikme* tasarrufu haline getirmek. Temel
  mühendislik sorunu: uzman yönlendirmesini konum başına olmaktan çıkarıp **blok
  başına bir kez** yapmak; böylece tek bir tahmin bloğun her konumunu ve turunu
  kapsar ve **uzman yükleme hacmi akıl yürütme döngü
  sayısından ayrılır** — buna, sonraki bloğun uzmanlarını
  geçerli bloğun hesaplama penceresi içinde yükleyen bloklar arası ön getirme eklenir. İlerleme,
  **eşleşen doğrulukta uçtan uca düşünme aşaması süresi** olarak ölçülür (asla tokens/s değil).

[Önceki sürüm kilometre taşları ve planlanan yerel motor desteği](docs/legacy-models.md#roadmap).

</details>

## Katkıda bulunma

<details>
<summary>Geliştirme iş akışı ve denetimler</summary>

Katkılar memnuniyetle karşılanır — sorun bildirimleri, PR'ler, benchmark raporları ve model
taşımaları da sayılır.

Derleme ve test [Test](edge0-infer/docs/testing.md) belgesinde anlatılır;
model varlığı gerektirmeyen denetimler:

```bash
cd edge0-infer
cmake --preset cpu && cmake --build --preset cpu
ctest --preset cpu -L "L0|L1"
```

İş akışı: çatalla → özellik dalı → `main` karşısında PR. Lütfen
testlerin geçmesini sağlayın ve yeni davranış için test ekleyin. Davranış değişikliği
üzerinde önce bir sorunda uzlaşın, ilgili düzeltmeleri tek bir PR'de toplayın ve en fazla iki
PR'nizi açık tutun.

</details>

## Atıf

Teknik rapor, 35B SSD akışı ve eğitilmiş yönlendirme tahminini kapsar.

edge0 işinize yararsa lütfen teknik raporumuza atıf yapın:

```bibtex
@article{lin2026other,
  title   = {The Other Half of the Memory Wall: Serving 35B MoEs from SSD
             with Trained Routing Prediction},
  author  = {Lin, Yu and Wang, Yiming and Cai, Runyuan and Liu, Hanze and
             Zeng, Xiaodong},
  journal = {arXiv preprint arXiv:2609.18063},
  year    = {2026},
  url     = {https://arxiv.org/abs/2609.18063}
}
```

## Bize ulaşın

- **Discord**: [edge0.ai/discord](https://edge0.ai/discord) — topluluk sohbeti ve destek
- **E-posta**: samuel@edge0.ai

Hatalar ve özellik istekleri için lütfen
[GitHub Issues](https://github.com/Edge0-AI/Edge0/issues) kullanın.

<details>
<summary><h2>Lisans</h2></summary>

### Çerçeve kodu

Çerçeve kodu [Apache-2.0](LICENSE) altında kalır. Paketlenmiş bileşenler kendi lisanslarını ve [bildirimlerini](NOTICE) korur; buna Strata için [MIT lisansı](edge0-strata/LICENSE) dahildir.

### Model lisansı

Edge0'a özgü model katkıları [Edge0 Community Model License 1.0](licenses/edge0-model/LICENSE) ile lisanslanır; bu lisans yalnızca Edge0'ın sahip olduğu veya lisanslamaya yetkili olduğu katkılara uygulanır. Önceden geçerli lisanslar değişmeden kalır.

Geçerli üst kaynak koşullarına tabi olarak lisans; kişisel kullanıma, araştırmaya, eğitime, değiştirmeye, ticari olmayan paylaşıma, iç kullanıma ve üretilen çıktıların ticari kullanımına izin verir. Özel değişikliklerin açıklanmasını veya bir Edge0 arayüz rozetini zorunlu kılmaz.

Aşağıdakiler için ayrı yazılı Edge0 izni gerekir:

- **Model satışları ve ücretli dağıtım**, kapsanan bağdaştırıcılar, deltalar ve asıl değeri model erişimi olan ticari paketler dahil.
- Ücret, abonelik, reklam veya ilgili sponsorlukla finanse edilen, çıkarım veya ince ayar sunan **ticari model hizmetleri**.
- Çıkarımın bir sunucuda veya kullanıcının aygıtında çalışmasından bağımsız **bağımsız ticari kodlama veya ofis asistanları**.

Tanımlar, istisnalar ve yeniden dağıtım gereksinimleri için lisansın tamamına bakın. Ticari lisanslama: [info@edge0.ai](mailto:info@edge0.ai).

### Üst kaynak koşulları ve kapsam

Qwen malzemeleri geçerli üst kaynak lisansına tabi kalır. Saklanan [Qwen Community License 1.0](licenses/edge0-model/third-party/Qwen-LICENSE.txt) değiştirilmeden yeniden üretilir; Edge0 izni, Qwen'in atıf veya ayrı ticari yetkilendirme gereksinimlerinden feragat etmez.

Atıf ve lisans kapsamı için [model NOTICE](licenses/edge0-model/NOTICE) belgesine bakın. Çerçeve ve üçüncü taraf kod lisansları etkilenmez.

<details>
<summary><b>Teşekkürler · model soyu ve motor katkıları</b></summary>

[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) ve [Strata](https://github.com/Niko1221/Strata) ekiplerine teşekkür ederiz. Edge0, Strata motoruna latent MoE desteği ekler. `edge0-strata`, Niko1221 ve Strata katkıda bulunanlarının Strata çatallamasıdır ve [MIT lisansını](edge0-strata/LICENSE) korur.

Edge0 çerçeve kodu [Apache-2.0](LICENSE) altında yayımlanır; paketlenmiş üçüncü taraf bileşenler kendi lisanslarını korur (bkz. [NOTICE](NOTICE)). [Önceki sürümler](docs/legacy-models.md#models) Qwen3.6 ve Ling model soyunu korur.

</details>

</details>
