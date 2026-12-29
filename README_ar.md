<p align="center"><img src="assets/edge0-release/hero.png" alt="Edge0" width="100%"></p>

<h1 align="center">Edge0</h1>

<p align="center">إطار استدلال MoE بالتدفق، مفتوح المصدر</p>

<br>

<p align="center">فكّر كبيرًا. شغّل هنا.<br>متفرّق. بالتصميم.</p>

<br>

<p align="center">macOS · iOS · Android · Linux · Windows<br>برنامج واحد لكل نماذج Edge0</p>

<p align="center"><sub>المشروع</sub><br>
<img src="assets/edge0-release/badge-group-divider.svg" alt="" width="540" height="16"><br>
<a href="https://arxiv.org/abs/2609.18063"><img src="assets/edge0-release/badges/arxiv-badge.svg" alt="arXiv / 2609.18063" height="18"></a> <a href="https://github.com/Edge0-AI/Edge0"><img src="assets/edge0-release/badges/github-badge.svg" alt="GitHub / Edge0-AI/Edge0" height="18"></a> <a href="https://edge0.ai/discord"><img src="assets/edge0-release/badges/discord-badge.svg" alt="Discord / Join us" height="18"></a> <a href="LICENSE"><img src="assets/edge0-release/badges/license-badge.svg" alt="License / Apache 2.0" height="18"></a> <a href="https://github.com/Edge0-AI/Edge0/releases"><img src="assets/edge0-release/badges/releases-badge.svg" alt="Windows · macOS / Download" height="18"></a>
</p>

<p align="center"><sub>أحدث إصدار</sub><br>
<img src="assets/edge0-release/badge-group-divider.svg" alt="" width="540" height="16"><br>
<a href="https://huggingface.co/Edge0/Edge0-145B-q3k"><img src="assets/edge0-release/badges/Edge0-145B-q3k-badge.svg" alt="Edge0 / 145B-Q3_K" height="18"></a> <a href="https://huggingface.co/Edge0/Edge0-145B-NVFP4"><img src="assets/edge0-release/badges/Edge0-145B-NVFP4-badge.svg" alt="Edge0 / 145B-NVFP4" height="18"></a> <a href="https://huggingface.co/Edge0/Edge0-120B-q3k"><img src="assets/edge0-release/badges/Edge0-120B-q3k-badge.svg" alt="Edge0 / 120B-Q3_K" height="18"></a> <a href="https://huggingface.co/Edge0/Edge0-120B-NVFP4"><img src="assets/edge0-release/badges/Edge0-120B-NVFP4-badge.svg" alt="Edge0 / 120B-NVFP4" height="18"></a>
</p>

<p align="center"><sub>إصدار سابق</sub><br>
<img src="assets/edge0-release/badge-group-divider.svg" alt="" width="540" height="16"><br>
<a href="https://huggingface.co/Edge0/Edge0-35B-A3B-preview"><img src="assets/edge0-release/badges/Edge0-35B-A3B-preview-hf-badge.svg" alt="Hugging Face / Edge0-35B-A3B-preview" height="18"></a> <a href="https://huggingface.co/Edge0/Edge0-8B-A1B-preview"><img src="assets/edge0-release/badges/Edge0-8B-A1B-preview-hf-badge.svg" alt="Hugging Face / Edge0-8B-A1B-preview" height="18"></a> <a href="https://www.modelscope.cn/models/Edge0/Edge0-35B-A3B-preview"><img src="assets/edge0-release/badges/Edge0-35B-A3B-preview-modelscope-badge.svg" alt="ModelScope / Edge0-35B-A3B-preview" height="18"></a> <a href="https://www.modelscope.cn/models/Edge0/Edge0-8B-A1B-preview"><img src="assets/edge0-release/badges/Edge0-8B-A1B-preview-modelscope-badge.svg" alt="ModelScope / Edge0-8B-A1B-preview" height="18"></a>
</p>

<p align="center"><a href="README.md">English</a> · <a href="README_zh.md">中文</a> · <a href="README_ja.md">日本語</a> · <a href="README_es.md">Español</a> · <a href="README_fr.md">Français</a> · <a href="README_ko.md">한국어</a> · العربية</p>

<p align="center"><a href="#news">الأخبار</a> · <a href="#about">عن المشروع</a> · <a href="#models">النماذج</a> · <a href="#quality">الجودة</a> · <a href="#benchmark">القياسات</a> · <a href="#getting-started">البدء</a></p>

<p align="center"><a href="https://edge0.ai/">موقع Edge0</a></p>

<br>

<a name="news"></a>

## الأخبار

<p><a href="docs/models/edge0-145b.md"><img src="assets/edge0-release/news/news-2026-11-13.svg" alt="13 نوفمبر 2026 · نموذجا 145B و120B · نموذجا Latent MoE لبطاقة NVIDIA واحدة، بصيغتي Q3_K وNVFP4." width="527"></a></p>

<p><a href="edge0-infer/README.md"><img src="assets/edge0-release/news/news-2026-11-04.svg" alt="4 نوفمبر 2026 · محرك استدلال موحّد · محرك مبني على GGML بواجهة C++ مشتركة وخادم محلي وأمثلة محادثة." width="527"></a></p>

<p><a href="https://github.com/Edge0-AI/Edge0/tree/pre-edge0-infer"><img src="assets/edge0-release/news/news-2026-09-30.svg" alt="30 سبتمبر 2026 · محركات لأربع منصات · محركات iOS وmacOS وAndroid وWindows؛ مؤرشفة عند pre-edge0-infer." width="527"></a></p>

<details open>
<summary>مزيد من التحديثات</summary>

<p><a href="https://arxiv.org/abs/2609.18063"><img src="assets/edge0-release/news/news-2026-09-16.svg" alt="16 سبتمبر 2026 · التقرير التقني لنموذج 35B · تقديم نماذج MoE بحجم 35B من SSD بتنبؤ توجيه مدرَّب." width="527"></a></p>

<p><a href="https://huggingface.co/Edge0/Edge0-35B-A3B-preview"><img src="assets/edge0-release/news/news-2026-09-08.svg" alt="8 سبتمبر 2026 · أول إصدار مفتوح المصدر · إطار edge0 ونموذجا المعاينة 35B و8B على Hugging Face وModelScope." width="527"></a></p>

<details>
<summary>ملاحظات الإصدار كاملة</summary>

- **[2026-11-13]** أصدرنا **`edge0-145b`** و**`edge0-120b`**، وهما نموذجا خليط خبراء كامن (latent mixture-of-experts) مشتقان من Qwen3.8-Flash-Next لبطاقة NVIDIA واحدة على Linux أو Windows. يعملان على [edge0-strata](edge0-strata/EDGE0.md)، الذي يشغّله أمرا `edge0-infer serve` و`edge0-infer chat` لهما؛ انظر [صفحة النموذج](docs/models/edge0-145b.md). الأوزان على Hugging Face: ‏[`Edge0-145B-q3k`](https://huggingface.co/Edge0/Edge0-145B-q3k) · [`Edge0-145B-NVFP4`](https://huggingface.co/Edge0/Edge0-145B-NVFP4) · [`Edge0-120B-q3k`](https://huggingface.co/Edge0/Edge0-120B-q3k) · [`Edge0-120B-NVFP4`](https://huggingface.co/Edge0/Edge0-120B-NVFP4).
- **[2026-11-04]** أصدرنا **محرك الاستدلال الموحّد [`edge0-infer`](edge0-infer/README.md)**: مبني على [GGML](https://github.com/ggml-org/ggml)، ويشغّل محرك واحد وواجهة C++ أصلية واحدة النموذج نفسه على macOS وiOS وAndroid وWindows، مع واجهة سطر أوامر وخادم محلي متوافق مع OpenAI وأمثلة تطبيقات محادثة لسطح المكتب وAndroid وiOS. يدعم الإصدار الأول `edge0-35b`، ويليه `edge0-8b` في إصدار لاحق. وهو يحل محل إطار Python والمحركات الخاصة بكل منصة؛ والكود السابق محفوظ عند الوسم [`pre-edge0-infer`](https://github.com/Edge0-AI/Edge0/tree/pre-edge0-infer).
- **[2026-09-30]** أصدرنا **محركات استدلال edge0 لأربع منصات — iOS وmacOS وAndroid وWindows** (المصدر عند الوسم [`pre-edge0-infer`](https://github.com/Edge0-AI/Edge0/tree/pre-edge0-infer)).
- **[2026-09-16]** تقريرنا التقني على arXiv: ‏[The Other Half of the Memory Wall: Serving 35B MoEs from SSD with Trained Routing Prediction](https://arxiv.org/abs/2609.18063).
- **[2026-09-08]** الإصدار الأول مفتوح المصدر من **edge0**، مع فئتي النماذج — [`Edge0-35B-A3B-preview`](https://huggingface.co/Edge0/Edge0-35B-A3B-preview) و[`Edge0-8B-A1B-preview`](https://huggingface.co/Edge0/Edge0-8B-A1B-preview) — على Hugging Face وModelScope.

</details>

</details>

<details open>
<summary><h2>الإصدار السابق</h2></summary>

← [دليل إصدار 35B / 8B](docs/legacy-models.md) — تنزيلات النماذج والبنية والقياسات والمنصات المدعومة وتعليمات الإعداد.

</details>

<a name="about"></a>

## عن المشروع

<p>Edge0 إطار استدلال MoE بالتدفق، مفتوح المصدر، لتشغيل نماذج متفرقة كبيرة على عتاد المستهلك.</p>

استخدمه عبر سطر الأوامر، أو خادم API محلي، أو تطبيق Edge0 Chat.

يقدّم أحدث إصدار نموذجي Latent MoE بحجم 145B و120B لبطاقة NVIDIA واحدة أو جهاز Mac بمعالج Apple Silicon.

دُرّب النموذجان أصلًا عند 4 بت، وكلاهما متاح بصيغتي Q3_K وNVFP4 لأعباء عمل الوكلاء المحليين.

يوفّر [`edge0-infer`](edge0-infer/README.md) أمري `serve` و`chat` مشتركين ويختار المحرك من مجلد النموذج. تعمل أحدث النماذج على [edge0-strata](edge0-strata/EDGE0.md)، وهو تفرّع من Strata؛ ويعمل إصدار 35B السابق على [المحرك الأصلي المبني على GGML](docs/legacy-models.md#native-engine-design).

### المنصات

يعتمد الدعم على النموذج ومحركه.

| المنصة | `edge0-145b`، `edge0-120b` ‏(edge0-strata) | `edge0-35b` ‏(المحرك الأصلي) |
| --- | --- | --- |
| **Linux** | بطاقة NVIDIA ‏(CUDA 13) | المعالج |
| **Windows** | بطاقة NVIDIA ‏(CUDA 13) | المعالج، Vulkan |
| **macOS** ‏(Apple Silicon) | Metal | Metal، المعالج |
| **iOS** | — | Metal |
| **Android** | — | المعالج |

استخدم [إعداد 145B / 120B](#getting-started) لأحدث إصدار. ويغطي [دليل الإصدار السابق](docs/legacy-models.md#platforms) الخلفيات الأصلية والبناءات الخاصة بكل منصة وأمثلة المحادثة. نقطة حفظ 8B متاحة، ودعم المحرك الأصلي لها مخطط له.

<a name="models"></a>

## النماذج

<p>145B / 120B هي سلسلة Latent MoE الحالية، مشتقة من Qwen3.8-Flash-Next ومدرَّبة أصلًا عند 4 بت.</p>

تعمل على edge0-strata عبر `edge0-infer serve` و`edge0-infer chat`، على Linux أو Windows ببطاقة NVIDIA وCUDA 13، أو على macOS بـMetal على Apple Silicon.

**145B Q3_K · RTX 5090 D 24 GB:** ‏121.2 tok/s لفك ترميز الوكيل · 3554.9 tok/s لمعالجة 16K المسبقة.

| الفئة | نقطة الحفظ الصادرة | ملف الاستدلال | المحرك |
|---|---|---|---|
| [`edge0-145b`](docs/models/edge0-145b.md) | [`Edge0/Edge0-145B-q3k`](https://huggingface.co/Edge0/Edge0-145B-q3k) · [NVFP4](https://huggingface.co/Edge0/Edge0-145B-NVFP4) | خبراء كامنون Q3_K أو NVFP4 ‏(1792)، 48 طبقة، 512 خبيرًا، K=10 | edge0-strata ✅ ‏(Linux أو Windows، بطاقة NVIDIA؛ macOS Apple Silicon، Metal) |
| [`edge0-120b`](docs/models/edge0-145b.md) | [`Edge0/Edge0-120B-q3k`](https://huggingface.co/Edge0/Edge0-120B-q3k) · [NVFP4](https://huggingface.co/Edge0/Edge0-120B-NVFP4) | خبراء كامنون Q3_K أو NVFP4 ‏(1280)، 48 طبقة، 512 خبيرًا، K=10 | edge0-strata ✅ ‏(Linux أو Windows، بطاقة NVIDIA؛ macOS Apple Silicon، Metal) |

<details open>
<summary><h3>نظرة عامة على النموذج · 145B Q3_K</h3></summary>

Q3_K · RTX 5090 D 24 GB. تستخدم المعالجة المسبقة مدخلًا من 16K token. ودرجات الجودة نتائج على مستوى النموذج.

<a href="assets/edge0-release/model-overview-145B-q3k.svg"><img src="assets/edge0-release/model-overview-145B-q3k.svg" alt="Edge0-145B Q3_K: البنية والجودة و121.2 tok/s لفك ترميز الوكيل و3554.9 tok/s للمعالجة المسبقة والأوزان حسب البناء" width="1600"></a>

</details>

<a name="quality"></a>

## الجودة

### 145B / 120B

ستة قياسات وستة نماذج. الأعلى أفضل. وتُعرض الدرجات حسب النموذج، لا كتقييمين منفصلين لصيغتي Q3_K وNVFP4.

<a href="assets/edge0-release/quality-overview.svg"><img src="assets/edge0-release/quality-overview.svg" alt="مقارنة ستة نماذج على DeepSWE 1.1 وTerminal-Bench 2.1 وHLE وGPQA-Diamond وIFBench وAA-LCR؛ بمقياس 0–100، مع تمييز القيم المفقودة" width="1400"></a>

[درجات قابلة للنسخ وكل أسماء النماذج](docs/models/edge0-145b.md#quality)

<details>
<summary>درجات قابلة للنسخ · النماذج الستة كلها</summary>

تشير القيم العريضة إلى أفضل درجة في كل عمود.

| النموذج | deepswe 1.1 | terminal-bench 2.1 | AA-LCR | IFBench | GPQA-Diamond | HLE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Edge0-145B** | **64.6** | **86.5** | 79.3 | 80.6 | 90.4 | 35.4 |
| **Edge0-120B** | 51.3 | 75.3 | 81.0 | 79.3 | 87.4 | 31.0 |
| DeepSeek-V4-Flash-0731 | 54.4 | 82.7 | 79.7 | 79.2 | 90.8 | 33.8 |
| Qwen3.8-Flash-Next | 58.7 | 83.3 | 79.1 | **81.3** | **91.7** | 35.9 |
| Qwen3.8-27B | 42.2 | 73.0 | **82.0** | 79.5 | 89.2 | 30.8 |
| Claude-Opus-4.6 (Max) | / | 78.2 | 78.0 | 62.5 | 91.3 | **40.0** |

</details>

<a name="speed"></a>
<a name="benchmark"></a>

## القياسات

### 145B / 120B

كل أرقام الإنتاجية بوحدة tok/s. ويستخدم العنوان الرئيسي **145B Q3_K** على RTX 5090 D 24 GB.

<details open>
<summary>جدول سرعة 145B · كل الأجهزة والبناءات</summary>

تُبرز الصفوف المظللة صيغة Q3_K. انقر الجدول لعرضه بالحجم الكامل.

<a href="assets/edge0-release/speed-145B.svg"><img src="assets/edge0-release/speed-145B.svg" alt="جدول سرعة Edge0-145B الكامل من ثمانية صفوف: معالجة 4K و16K المسبقة وفك ترميز المحادثة والوكيل وكل الأجهزة والبناءات المقاسة" width="1400"></a>

<details>
<summary>بيانات سرعة 145B قابلة للنسخ</summary>

| الجهاز | البناء | معالجة 4K المسبقة | معالجة 16K المسبقة | فك ترميز المحادثة | فك ترميز الوكيل |
|---|---|---:|---:|---:|---:|
| RTX 5090 D 24 GB | Q3_K | 2169.9 | 3554.9 | 99.7 | **121.2** |
| RTX 5090 D 24 GB | NVFP4 | 1839.6 | 3165.7 | 79.6 | 98.3 |
| RTX 4090 24 GB | Q3_K | 2042.0 | 3179.4 | 69.9 | 91.7 |
| RTX 3090 24 GB ‏(قياس مجتمعي) | Q3_K | 1195.5 | 1481.2 | 48.6 | 52.8 |
| RTX Spark N1X 60 GiB | Q3_K | 674.0 | 770.3 | 37.7 | 36.7 |
| RTX Spark N1X 60 GiB | NVFP4 | 821.2 | 922.4 | 40.1 | 46.0 |
| Apple M2 Ultra ‏(Metal) | Q3_K | 755.6 | 800.3 | 60.9 | 57.0 |
| 16 GiB VRAM + 20 GiB RAM | Q3_K | 249 | 335 | 36.8 | 44.9 |

</details>

</details>

<details>
<summary>شروط قياس 145B · ميزانية مقيدة وإقامة في الذاكرة</summary>

صفوف `16 GiB VRAM + 20 GiB RAM` هي بطاقة RTX 5090 D 24 GB نفسها، لا بطاقة مختلفة. تُقيَّد VRAM بخيار `--vram-reserve-mib 8192`، وذاكرة النظام بمجموعة تحكم cgroup ‏(`MemoryMax=20G`، بلا مبادلة swap). ومع تفعيل الإقامة، تحتفظ البطاقة نفسها بصيغة **Q3_K** ‏(40.81 GiB من الأوزان)
موزعة 23.14 GiB VRAM + 31.28 GiB RAM، وبصيغة **NVFP4** ‏(47.79 GiB) موزعة 23.25 GiB VRAM + 38.27 GiB RAM — مجموعتا خبراء منفصلتان،
ولا يُحسب شيء مرتين.

انظر [الاستخدام واستكشاف الأخطاء](#usage-help) لخيارات توفير الذاكرة.

ميزانية 16 GiB VRAM + 20 GiB RAM حد اختبار، لا حد أدنى لمتطلبات النظام. وصف Apple M2 Ultra قياس Metal.

صف `RTX 3090 24 GB (community-measured)` نتيجة مجتمعية على RTX 3090 24 GB، قِيست بـEdge0 v0.2.0 ‏(`3203c39`) وإعدادات `edge0-infer serve` الافتراضية الأصلية. المصدر: [MAJOR//minor, CUDA Recipes 006](https://majorminor.xyz/research/cuda-recipes-006) و[النتائج الخام](https://github.com/majorminorlabs/cuda-recipes/tree/main/006-edge0-145b).

</details>

<details open>
<summary>جدول سرعة 120B · كل الأجهزة والبناءات</summary>

<a href="assets/edge0-release/speed-120B.svg"><img src="assets/edge0-release/speed-120B.svg" alt="جدول سرعة Edge0-120B الكامل من ثمانية صفوف" width="1400"></a>

<details>
<summary>بيانات سرعة 120B قابلة للنسخ</summary>

| الجهاز | البناء | معالجة 4K المسبقة | معالجة 16K المسبقة | فك ترميز المحادثة | فك ترميز الوكيل |
|---|---|---:|---:|---:|---:|
| RTX 5090 D 24 GB | Q3_K | 3236.7 | 4576.5 | 130.2 | **144.6** |
| RTX 5090 D 24 GB | NVFP4 | 2668.5 | 4357.1 | 124.9 | 135.5 |
| RTX 4090 24 GB | Q3_K | 2637.5 | 3551.1 | 95.0 | 104.9 |
| RTX Spark N1X 60 GiB | Q3_K | 987.0 | 1081.7 | 47.2 | 68.4 |
| RTX Spark N1X 60 GiB | NVFP4 | 996.4 | 1066.9 | 45.1 | 68.9 |
| Apple M2 Ultra ‏(Metal) | Q3_K | 867.6 | 908.7 | 60.4 | 63.0 |
| 16 GiB VRAM + 20 GiB RAM | Q3_K | 430 | 778 | 62.4 | 73.3 |
| 16 GiB VRAM + 20 GiB RAM | NVFP4 | 361.1 | 619.7 | 51.3 | 59.9 |

</details>

صفوف `16 GiB VRAM + 20 GiB RAM` هي بطاقة RTX 5090 D 24 GB مجددًا، مقيدة بمجموعة تحكم cgroup إلى ميزانية 16 GiB VRAM و
20 GiB من ذاكرة النظام — لا بطاقة مختلفة. ومع تفعيل الإقامة، تحتفظ البطاقة نفسها بصيغة **Q3_K** ‏(27.98 GiB من الأوزان)
موزعة 22.93 GiB VRAM + 18.40 GiB RAM، وبصيغة **NVFP4** ‏(32.96 GiB) موزعة 23.02 GiB VRAM + 23.40 GiB RAM — مجموعتا خبراء منفصلتان،
ولا يُحسب شيء مرتين.

تستخدم قراءات الإقامة هذه تفعيل إقامة الخبراء وخيار `--no-prefill-borrow` وذاكرة محادثة conv cache = 0 وkv-resident = 0. وتُقاس ذاكرة المضيف بصيغة `RssAnon + RssShmem`. هذه قراءات من تشغيل واحد، لا حد أدنى لمتطلبات النظام. انظر [الاستخدام واستكشاف الأخطاء](#usage-help) لخيارات توفير الذاكرة.

</details>

<details open>
<summary><h2>في أثناء العمل</h2></summary>

<p align="center"><a href="assets/edge0-release/showcase.mp4"><img src="assets/edge0-release/showcase-poster.svg" alt="تشغيل عرض Edge0-145B ومدته دقيقتان وثانية واحدة" width="480"></a></p>

<p align="center">سُجّل بـEdge0-145B · <a href="assets/edge0-release/showcase.mp4">فتح الفيديو ↗</a></p>

<details>
<summary>خمسة عروض · دليل الفصول</summary>

| الوقت | العرض |
| --- | --- |
| 0:00 | محادثة وبرمجة محليتان |
| 0:36 | إنتاج فيديو |
| 0:58 | مانهاتن ثلاثية الأبعاد |
| 1:19 | بناء عالم كاتدرائية |
| 1:38 | تصميم لوحة دوائر مطبوعة PCB |

[علامات الفصول ‏(VTT)](assets/edge0-release/showcase-chapters.vtt)

</details>

</details>

## البنية

يضغط Latent MoE مدخلات الخبراء مع إبقاء الانتباه بكامل عرضه. يستخدم نموذج 145B عرضًا كامنًا قدره 1792، ويستخدم نموذج 120B عرضًا قدره 1280. ويوجّه كلاهما كل token إلى 10 من 512 خبيرًا، إلى جانب خبير مشترك واحد.

<details open>
<summary>تفاصيل البنية · المخطط والإعدادات</summary>

<a href="assets/edge0-release/arch-145B.svg"><img src="assets/edge0-release/arch-145B.svg" alt="بنية Edge0-145B وتوجيه الخبراء" width="1760"></a>

[الإعدادات الكاملة والتوجيه وملفا النموذجين](docs/models/edge0-145b.md#model-profile).

</details>

<a name="quick-start"></a>
<a name="getting-started"></a>

## البدء

### 145B / 120B · edge0-strata

يعمل كل مجلد نموذج (Q3_K أو NVFP4، Edge0-145B أو Edge0-120B) عبر `edge0-infer`، من سطر الأوامر أو من تطبيق Edge0 Chat لسطح المكتب. أبقِ المجلد كما هو:
يتعرف `edge0-infer` على النموذج من قيمة `model_name` في ملف `model.json` الخاص به.

لنموذجي 145B و120B، استخدم `serve` أو `chat`؛ فأمر `run` يخص المحرك الأصلي.

<details>
<summary>ملاحظات المنصات والتوثيق</summary>

تغطي تعليمات البناء بطاقات NVIDIA مع CUDA 13 على Linux أو Windows ‏(x64 أو ARM64)، وMetal على macOS بمعالج Apple Silicon.

</details>

<details>
<summary>تعليمات البناء وسطر الأوامر</summary>

**1. البناء.** انسخ المستودع، ثم ابنِ جزأين. شغّل أوامر الإطلاق التالية من مجلد `edge0-infer/`:

```bash
git clone https://github.com/Edge0-AI/Edge0.git edge0
```

- **edge0-strata**، وهو المحرك: اتبع قسم "Build (Linux, NVIDIA)" أو "Build (Windows, NVIDIA)" أو "Build (macOS, Apple Silicon)" في [edge0-strata/EDGE0.md](edge0-strata/EDGE0.md).
- **edge0-infer**: اتبع قسم "Build" ‏(Linux) أو "Windows" في [edge0-infer/docs/getting-started.md](edge0-infer/docs/getting-started.md).

**2. التشغيل من سطر الأوامر.** مرّر مجلد نموذج واحدًا، مثل `Edge0-145B-q3k`، لا المجلد الذي يضم عدة مجلدات.
على Windows يكون البرنامج `build\windows\bin\edge0-infer.exe`.

```bash
build/cpu/bin/edge0-infer serve --model /path/to/Edge0-145B-q3k
```

يطبع `Listening: http://127.0.0.1:8000 model=<name>` بمجرد تحميل الأوزان، حيث `<name>` هي `edge0_145b`،
ثم يقدّم نقاط نهاية متوافقة مع OpenAI وAnthropic:

```bash
curl localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{"model":"edge0_145b","messages":[{"role":"user","content":"hi"}],"max_tokens":64}'
```

يفتح أمر `edge0-infer chat --model /path/to/Edge0-145B-q3k` جلسة تفاعلية بدلًا من ذلك. مزيد من الخيارات:
[edge0-infer/docs/edge0-145b.md](edge0-infer/docs/edge0-145b.md).

</details>

<details>
<summary>بطاقتا رسوميات · طبقة خبراء البطاقة الثانية</summary>

تحتفظ بطاقة NVIDIA ثانية بالخبراء الذين لا تتسع لهم VRAM البطاقة الأولى، ويستخدمها فك الترميز
لصيغتي الخبراء كلتيهما. ولا تحتاج البطاقتان إلى NVLink أو P2P.

يشغّل `edge0-infer` المحرك على بطاقة واحدة (خياره `--device` لبطاقة واحدة)، لذا لبطاقتين شغّل
المحرك بالإعدادات التي يقرأها `serve/server.py --config` ‏(وتضم `exe` و`args` و`cwd` و`env`):

- عيّن `"gpu": [0, 1]` — الجهاز 0 في المحرك هو البطاقة الأولى، والجهاز 1 هو الثانية؛
- أضف إلى `"args"`: ‏`"--peer-device", "1", "--peer-reserve-mib", "1024", "--peer-slots", "0"`.

```bash
cd /path/to/Edge0-145B-q3k
/path/to/edge0-strata/.venv/bin/python /path/to/edge0-strata/serve/server.py \
  --engine strata --config ./model-two-gpus.json
```

يطبع سجل بدء التشغيل طبقة البطاقة الثانية (`peer GPU 1: … experts, … GiB`)، ويقدّم الخادم
نقاط النهاية نفسها كما على بطاقة واحدة. لا يمكن الجمع بين `--peer-device` وخيار `--layer-split` أو
`--expert-cache-device1..3`. المزيد: [بطاقتان](edge0-strata/EDGE0.md#two-gpus-linux-nvidia).

</details>

<details>
<summary>تطبيق سطح المكتب · Windows · macOS</summary>

⬇️ **التنزيل:** **[إصدارات GitHub](https://github.com/Edge0-AI/Edge0/releases)**

افتح **Edge0 Chat** على Windows أو macOS ‏(Apple Silicon). ومن قسم **Models**، نزّل نموذجًا من Hugging Face أو ModelScope، أو أضف مجلد نموذج لديك بالفعل، مثل `Edge0-145B-q3k`، ثم حمّله لتشغيل النموذج محليًا. على macOS يعرض التطبيق المجلدات الأربعة كلها ويشغّلها على Metal؛ وتحتفظ مجلدات NVFP4 بمجموعة الخبراء كاملة في الذاكرة الموحدة. لبناء التطبيق من المصدر، اتبع دليل [Edge0 Chat](edge0-infer/examples/desktop/README.md).

</details>

<details>
<summary>الصور · الرؤية</summary>

ملف `mmproj-BF16.gguf` في مجلد النموذج هو مشفّر الرؤية. أضف ما يلي إلى `model.json` الخاص بالنموذج، بجانب `args`:

```json
"vision": {"exe": "/path/to/strata-vision", "mmproj": "./mmproj-BF16.gguf",
           "model": "./model-skeleton.gguf", "gpu": false}
```

وأضف `--vision` إلى `"args"`. يأتي `strata-vision` مع أرشيف المحرك الذي يجلبه `setup.py --setup --vision yes`.
ومصدره موجود أيضًا في هذا المستودع، في `edge0-strata/tools/vision/`: مشروع CMake منفصل لا يترجمه
البناء الرئيسي، ويُبنى مقابل نسخة llama.cpp عند commit المحرك المثبّت (`third_party/llama.cpp` غير مضمّن؛ والشجرة
التي جلبه CMake الرئيسي فيها لديها نسخة في `build/_deps/strata_llamacpp-src`):

```sh
cmake -S edge0-strata/tools/vision -B build-vision -DLLAMA_DIR=/path/to/llama.cpp
cmake --build build-vision --target strata-vision
```

يقول السجل عندها `images on`؛ أرسل صورة بأمر `/image` في المحادثة، أو جزء `image_url` عبر OpenAI API.

</details>

<a name="memory-update"></a>
<a name="deployment-qa"></a>
<a name="memory-deployment"></a>
<a name="usage-help"></a>

## الاستخدام واستكشاف الأخطاء

145B / 120B · خيارات الذاكرة

<details>
<summary><a name="low-memory"></a>ذاكرة قليلة · تفريغ إلى SSD</summary>

- **وضع SSD:** ‏`--mmap-experts` — قراءة الخبراء غير المخزنين مؤقتًا من SSD عند الطلب.
- **وسائط الذاكرة القليلة:**

```bash
--resident-budget-gib 20 --expert-profile expert-profile.bin
```

حتى **20 GiB** من ذاكرة المضيف لذاكرة الخبراء المؤقتة؛ ويُقرأ الخبراء غير المخزنين مؤقتًا من SSD عند الطلب. يشمل ذلك `--mmap-experts` وذاكرتي GPU وRAM منفصلتين تلقائيًا.

**مطلوب:** ملف خبراء ثابت. استبدل `expert-profile.bin` بمسار ملفك.

</details>
<details>
<summary><a name="ram-budget"></a>ميزانية RAM · ما تغطيه 20 GiB</summary>

- **ذاكرة الخبراء المؤقتة:** يحدّ `--resident-budget-gib 20` تخزين الخبراء مؤقتًا في ذاكرة المضيف عند **20 GiB**، ويُخفَض أكثر ليناسب الذاكرة المتاحة.
- **إجمالي RAM:** ذاكرة الخبراء المؤقتة + تخصيصات وقت التشغيل الأخرى. لا يعيّن هذا الخيار حدًا لإجمالي ذاكرة العملية.
- **حد القياس:** ميزانية اختبار إجمالي RAM البالغة 20 GiB شرط قياس منفصل.

</details>
<details>
<summary><a name="expert-residency"></a>GPU / RAM · تجنّب تكرار الخبراء</summary>

- **التفعيل:** `--resident-experts` أو `--resident-budget-gib N`، مع `--expert-profile` ثابت.
- **الأثر:** الخبراء المخزنون مؤقتًا في VRAM لا يحتاجون نسخة مكررة في RAM. متوافق مع التحميل من SSD.
- **الافتراضي:** معطّل، تفضيلًا للسرعة.
- **يُفعَّل تلقائيًا:** `--mmap-experts` و`--resident-cpu-experts` و`--resident-pin`.

</details>

### ضوابط السعة · VRAM وذاكرة المضيف

تعيش هذه الضوابط في `model.json` الخاص بالحزمة (`args` للخيارات و`env` لمتغيرات البيئة)، لذا ينطبق أي تغيير هناك
على كل تشغيل للنموذج.

| الخيار | المعنى | الافتراضي |
|---|---|---|
| `--vram-reserve-mib N` | VRAM تُترك حرة لسطح المكتب وبرنامج التشغيل والعمليات الأخرى؛ ويحدد المحرك أحجام ذواكره المؤقتة مما يتبقى. | `700` |
| `--expert-cache N\|auto` | خانات الخبراء المحفوظة في VRAM. تستنتج `auto` العدد من VRAM الحرة بعد البصمة الثابتة (الإسقاطات ومسودة MTP ومخازن التحقق ومخازن D/U على الجهاز). | `0` |
| `--kv-resident N` | خلايا KV محفوظة في VRAM لكل طبقة QSA؛ ويتدفق الباقي من ذاكرة مضيف مثبّتة، مما يحرر VRAM للخبراء. | `0` |
| `--spec N` | نافذة تحقق مُسوِّد MTP: عدد tokens المقترحة في كل فحص. تحتاج النافذة الأكبر مخازن تحقق أكبر (حوالي 180 MiB عند 4) وتؤتي ثمارها حين يكون لكل نافذة كلفة ثابتة لكل طبقة. وبلا طبقة MTP لا يوجد تخمين. | `4` |
| `--resident-budget-gib N` | حد لذاكرة الخبراء المؤقتة في ذاكرة المضيف. تحتفظ فقط بالخبراء الذين **لا** تحتفظ بهم ذاكرة VRAM المؤقتة، فتكون المجموعتان منفصلتين، وتُقيَّد القيمة بالذاكرة المتاحة ناقص هامش. يحتاج `--expert-profile` ثابتًا. | `0` |
| `--mmap-experts` | قراءة الخبراء عبر ملف الحزمة عند الطلب بدل تثبيتهم، فلا يقيم شيء في RAM. | معطّل |

## التوثيق

**أحدث إصدار · 145B / 120B**

- [النماذج والقياسات والبنية](docs/models/edge0-145b.md)
- [edge0-strata · عقد البناء والإطلاق](edge0-strata/EDGE0.md)
- أدلة نماذج edge0-infer: ‏[145B](edge0-infer/docs/edge0-145b.md) / [120B](edge0-infer/docs/edge0-120b.md)

**الإطار**

- [edge0-infer](edge0-infer/README.md) · سطر الأوامر والخادم المحلي وتطبيقات المحادثة
- [الخادم المحلي](edge0-infer/docs/local-server.md) / [الاختبار](edge0-infer/docs/testing.md)
- [أدوات أصول النماذج وإضافة نموذج](edge0-infer/tools/assets/README.md)

<details>
<summary>الإصدار السابق · توثيق النماذج والمحرك الأصلي</summary>

- [دليل إصدار 35B / 8B](docs/legacy-models.md)
- [توجيه MoE والخبراء](docs/moe.md) / [الموجّه المسبق](docs/prerouter.md)
- مراجع النماذج: [edge0-35b](docs/models/edge0-35b.md) / [edge0-8b](docs/models/edge0-8b.md)
- [البدء](edge0-infer/docs/getting-started.md): البناء الأصلي وأصول النماذج والتشغيل والمحادثة والتقديم عبر المنصات المدعومة
- [الإعدادات](edge0-infer/docs/configuration.md) / [واجهة Native API](edge0-infer/docs/native-api.md)
- [البنية](edge0-infer/docs/architecture.md) / [تصميم المحرك الأصلي](edge0-infer/docs/architecture.md#native-engine) / [القيود المعروفة](edge0-infer/docs/limitations.md)
- [القياس](edge0-infer/docs/benchmarking.md)
- التقرير التقني: [The Other Half of the Memory Wall](https://arxiv.org/abs/2609.18063) ‏([PDF](paper/main.pdf))

</details>

## خارطة الطريق

<details>
<summary>الربع الرابع 2026 · البنية والاستدلال</summary>

**النماذج والخوارزميات**

يعمل الربع الرابع على جبهتين: إدخال بنية من الجيل التالي إلى
الإطار، وتحويل الاستدلال الكامن إلى توفير حقيقي في زمن الاستجابة
لا توفير حسابي فحسب.

- **دعم بنية الجيل التالي (فئة Qwen3.8-Flash)** — تشغيل الانتباه
  الخطي الهجين (GDN + QSA) والبقايا متعددة الفروع المبوّبة وطوبولوجيات تضمين
  N-gram على edge0. تناسب هذه التصاميم تفريغ التدفق إلى SSD
  بطبيعتها: فالانتباه ذو الحالة O(1) يمنع التفكير الطويل من أن يصبح
  مشكلة ذاكرة KV مؤقتة، وجداول N-gram للبحث فقط تتدفق عند الطلب. الهدف:
  تعمل الفئة على جهاز واحد وتُقاس ضمن فجوة مقبولة
  من الأساس fp16.
- **التفكير الكامن + التنبؤ المسبق بالخبراء على دفعات** — جعل الاستدلال
  الكامن توفيرًا في *زمن الاستجابة*، لا في الحساب فقط. المشكلة
  الهندسية الجوهرية: نقل توجيه الخبراء من كل موضع إلى **مرة واحدة
  في كل كتلة**، بحيث يغطي تنبؤ واحد كل موضع وجولة في
  الكتلة و**ينفصل حجم تحميل الخبراء عن عدد جولات حلقة
  الاستدلال** — إضافة إلى جلب مسبق عبر الكتل يحمّل خبراء الكتلة التالية
  داخل نافذة حساب الكتلة الحالية. ويُقاس التقدم بزمن
  **مرحلة التفكير من الطرف إلى الطرف عند دقة متطابقة** (أبدًا بوحدة tokens/s).

[معالم الإصدار السابق ودعم المحرك الأصلي المخطط له](docs/legacy-models.md#roadmap).

</details>

## المساهمة

<details>
<summary>سير عمل التطوير والفحوص</summary>

المساهمات مرحب بها — القضايا وطلبات السحب وتقارير القياسات ونقول
النماذج كلها تُحتسب.

يُشرح البناء والاختبار في [الاختبار](edge0-infer/docs/testing.md)؛
والفحوص التي لا تحتاج أصول نماذج هي:

```bash
cd edge0-infer
cmake --preset cpu && cmake --build --preset cpu
ctest --preset cpu -L "L0|L1"
```

سير العمل: تفرّع fork ← فرع ميزة ← طلب سحب مقابل `main`. يرجى إبقاء
الاختبارات ناجحة وإضافة اختبارات للسلوك الجديد. اتفق على تغيير السلوك
في قضية أولًا، وضع الإصلاحات ذات الصلة في طلب سحب واحد، وأبقِ طلبَي سحب
من طلباتك مفتوحين على الأكثر.

</details>

## الاستشهاد

يغطي التقرير التقني تدفق 35B من SSD والتنبؤ المدرَّب بالتوجيه.

إن وجدت edge0 مفيدًا، فيرجى الاستشهاد بتقريرنا التقني:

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

## تواصل معنا

- **Discord**: ‏[edge0.ai/discord](https://edge0.ai/discord) — محادثة المجتمع والدعم
- **البريد الإلكتروني**: samuel@edge0.ai

للأخطاء وطلبات الميزات، يرجى استخدام
[قضايا GitHub](https://github.com/Edge0-AI/Edge0/issues).

<details>
<summary><h2>الترخيص</h2></summary>

### كود الإطار

يبقى كود الإطار تحت [Apache-2.0](LICENSE). وتحتفظ المكونات المضمّنة بتراخيصها و[إشعاراتها](NOTICE) الخاصة، بما في ذلك [ترخيص MIT](edge0-strata/LICENSE) الخاص بـStrata.

### ترخيص النماذج

مساهمات نماذج Edge0 الخاصة مرخصة بموجب [Edge0 Community Model License 1.0](licenses/edge0-model/LICENSE)، الذي ينطبق فقط على المساهمات التي تملكها Edge0 أو مخوّلة بترخيصها. وتبقى التراخيص السابقة الصالحة دون تغيير.

مع مراعاة شروط الجهات الأصلية المنطبقة، يسمح الترخيص بالاستخدام الشخصي والبحث والتعليم والتعديل والمشاركة غير التجارية والاستخدام الداخلي والاستخدام التجاري للمخرجات المولّدة. ولا يشترط الإفصاح عن التعديلات الخاصة ولا شارة واجهة Edge0.

يلزم إذن كتابي منفصل من Edge0 لما يلي:

- **بيع النماذج والتوزيع المدفوع**، بما في ذلك المحوّلات والفروق والحزم التجارية المشمولة التي قيمتها الجوهرية هي الوصول إلى النموذج.
- **خدمات النماذج التجارية** التي تقدّم الاستدلال أو الضبط الدقيق، والمموّلة بالرسوم أو الاشتراكات أو الإعلانات أو رعاية ذات صلة.
- **مساعدات البرمجة أو المكتب التجارية المستقلة**، سواء جرى الاستدلال على خادم أو على جهاز المستخدم.

انظر الترخيص الكامل للتعريفات والاستثناءات ومتطلبات إعادة التوزيع. الترخيص التجاري: [info@edge0.ai](mailto:info@edge0.ai).

### شروط الجهات الأصلية والنطاق

تبقى مواد Qwen خاضعة لترخيص جهتها الأصلية المنطبق. ويُعاد نشر [Qwen Community License 1.0](licenses/edge0-model/third-party/Qwen-LICENSE.txt) المحفوظ دون تغيير؛ ولا يعفي إذن Edge0 من متطلبات Qwen للإسناد أو التخويل التجاري المنفصل.

انظر [إشعار النماذج](licenses/edge0-model/NOTICE) للإسناد ونطاق الترخيص. ولا تتأثر تراخيص كود الإطار والجهات الخارجية.

<details>
<summary><b>شكر وتقدير · نسب النماذج واعتمادات المحرك</b></summary>

نشكر الفرق وراء [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) و[Strata](https://github.com/Niko1221/Strata). تضيف Edge0 دعم Latent MoE إلى محرك Strata. و`edge0-strata` تفرّع من Strata بواسطة Niko1221 ومساهمي Strata ويحتفظ بـ[ترخيص MIT](edge0-strata/LICENSE) الخاص به.

كود إطار Edge0 صادر تحت [Apache-2.0](LICENSE)؛ وتحتفظ المكونات الخارجية المضمّنة بتراخيصها الخاصة (انظر [NOTICE](NOTICE)). وتحتفظ [الإصدارات السابقة](docs/legacy-models.md#models) بنسب نماذج Qwen3.6 وLing.

</details>

</details>
