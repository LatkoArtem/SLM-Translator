# 🌐 SLM Translator - English-Ukrainian Neural Machine Translation

SLM Translator v2 — це невелика, але досить потужна нейронна модель машинного перекладу між англійською та українською мовами. Проект побудований навколо власної реалізації **Transformer**-архітектури в PyTorch та кастомного **BPE (Byte-Pair Encoding)** токенізатора.

Мета проекту:

- створити компактну двомовну модель (EN↔UA), яку можна запускати на звичайному GPU/навіть CPU;
- показати «з нуля» повний цикл: від підготовки даних та токенізації до тренування, логування та збереження чекпоінтів;
- надати базу, яку легко розширити (більший словник, більше шарів, інші мовні пари, веб-інтерфейс тощо).

### 🔗 Швидкі посилання

- 📁 Датасет (train/val): [Google Drive](https://drive.google.com/drive/folders/1MZXBI_eIP19__E9oV3w1MwPnI3w2wavr?usp=sharing)
- 🧠 Готові моделі (.pth): [Google Drive](https://drive.google.com/drive/folders/1FVG1atZa_lXwmCeT-WKd0ysxSK8Sn6EK?usp=sharing)
- 🌍 Джерело паралельних даних: [ParaCrawl English-Ukrainian Bonus Parallel Corpus](https://paracrawl.eu/news/item/17-english-ukrainian-bonus-parallel-corpus)

Компактна нейронна модель для переведення англійської мови на українську (і навпаки), побудована на архітектурі **Transformer** з використанням **BPE (Byte-Pair Encoding)** токенізації.

## 📋 Зміст

- [Описання проекту](#описання-проекту)
- [Структура проекту](#структура-проекту)
- [Встановлення](#встановлення)
- [Завантаження моделей](#завантаження-моделей)
- [Використання](#використання)
- [Архітектура моделі](#архітектура-моделі)
- [Датасет](#датасет)
- [Тренування](#тренування)
- [Результати](#результати)

## 🎯 Описання проекту

**SLM Translator v2** — це мала мова модель (Small Language Model), спеціалізована на задачах машинного перекладу між англійською та українською мовами. Проект демонструє реалізацію Transformer архітектури з нуля на PyTorch.

### Ключові особливості:

- ✅ Двостороння трансляція (EN↔UA)
- ✅ Компактна архітектура з 512D embedding та 6 шарами
- ✅ BPE токенізація з 29,218 підслів
- ✅ Тренування з gradient accumulation та warmup
- ✅ Mixed precision training (AMP)
- ✅ Validation на окремому датасеті

## 📁 Структура проекту

```
SLM Translator/
├── README.md                           # Цей файл
├── model_v2/
│   ├── slm-translator-2v-plus.ipynb   # Головний Jupyter notebook
│   ├── translator_test.py              # Скрипт для тестування моделей
│   ├── train.txt                       # Тренувальний датасет (EN-UA паралельні пари)
│   ├── val.txt                         # Валідаційний датасет
│   ├── mapping_29218.json              # BPE vocabulary mapping
│   ├── transformer_aggressive_ep10.pth # Ваги моделі (тільки параметри)
│   ├── checkpoint_aggressive_ep10.pth  # Чекпоінт епохи 10 (модель + оптимайзер + scheduler)
│   └── training_log_aggressive_v2.csv  # Логи тренування (loss, accuracy, LR)
└── .gitignore                          # Гіт конфіг
```

## 🚀 Встановлення

### Вимоги

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.8+ (опціонально, для GPU прискорення)

### Кроки встановлення

```bash
# 1. Клонуйте репозиторій
git clone <repository-url>
cd "SLM Translator"

# 2. Встановіть залежності
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install jupyter tqdm pandas numpy

# 3. Завантажте моделі та датасет (див. розділ нижче)
```

## 📥 Завантаження моделей

### Варіант 1: Завантажити з Google Drive (рекомендовано)

Всі необхідні файли знаходяться в одному місці:

**🔗 [Папка з моделями на Google Drive](https://drive.google.com/drive/folders/1FVG1atZa_lXwmCeT-WKd0ysxSK8Sn6EK?usp=sharing)**

Завантажте файли:

- `checkpoint_aggressive_ep10.pth` (основний чекпоінт моделі)
- `transformer_aggressive_ep10.pth` (параметри моделі)
- `mapping_29218.json` (BPE словник)

Розмістіть їх у папці `model_v2/`.

### Варіант 2: Тренування моделі з нуля

Якщо хочете перетренувати модель:

1. Завантажте датасет з [Google Drive](https://drive.google.com/drive/folders/1MZXBI_eIP19__E9oV3w1MwPnI3w2wavr?usp=sharing)
2. Розмістіть `train.txt` та `val.txt` у папці `model_v2/`
3. Запустіть notebook `slm-translator-2v-plus.ipynb`

## 💻 Використання

### Варіант 1: Через Python скрипт

```python
import torch
import json
from collections import defaultdict

# Завантажте модель та конфігурацію
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Завантажте BPE словник
with open("model_v2/mapping_29218.json") as f:
    mapping_dict = {int(k): v for k, v in json.load(f).items()}

base_vocab_size = max(mapping_dict.keys()) + 1
ID_2UA = base_vocab_size + 0
ID_2EN = base_vocab_size + 1
PAD_IDX = base_vocab_size + 2

# Завантажте модель
# (див. notebook для повного коду архітектури та завантаження)
checkpoint = torch.load("model_v2/checkpoint_aggressive_ep10.pth", map_location=device)
# ... завантажте модель з checkpoint['model_state_dict']

# Переводьте текст
# (див. translator_test.py для реалізації)
```

### Варіант 2: Через Jupyter Notebook

Запустіть `model_v2/slm-translator-2v-plus.ipynb`:

```bash
jupyter notebook model_v2/slm-translator-2v-plus.ipynb
```

### Варіант 3: Тестування (translator_test.py)

```bash
cd model_v2
python translator_test.py
```

## 🏗️ Архітектура моделі

### Параметри архітектури

| Параметр                      | Значення |
| ----------------------------- | -------- |
| Embedding Dimension (d_model) | 512      |
| Feed-Forward Dimension        | 2048     |
| Attention Heads               | 8        |
| Encoder Layers                | 6        |
| Decoder Layers                | 6        |
| Max Sequence Length           | 128      |
| Dropout                       | 0.1      |

### Компоненти

- **MultiHeadSelfAttention**: 8-head self-attention механізм
- **RMSNorm**: Root Mean Square Layer Normalization
- **EncoderLayer**: Автоенкодер з self-attention та FFN
- **DecoderLayer**: Декодер з masked self-attention, cross-attention та FFN
- **TransformerEncoder/Decoder**: Стек шарів з позиційним кодуванням
- **BPE Tokenizer**: Byte-Pair Encoding з 29,218 підслів

### Параметри тренування

| Параметр            | Значення                           |
| ------------------- | ---------------------------------- |
| Batch Size          | 16                                 |
| Accumulation Steps  | 16                                 |
| Learning Rate       | 5e-4                               |
| Optimizer           | AdamW                              |
| Loss Function       | CrossEntropyLoss з label smoothing |
| Warmup Steps        | 1000                               |
| Max Steps per Epoch | 10000                              |

## 📊 Датасет

### Джерело даних

Датасет складається з паралельних англійсько-українських пар з проекту **ParaCrawl**:

🔗 **[ParaCrawl English-Ukrainian Bonus Parallel Corpus](https://paracrawl.eu/news/item/17-english-ukrainian-bonus-parallel-corpus)**

### Структура датасету

**Формат**: Tab-separated values (TSV)

```
English sentence	Ukrainian sentence
Hello	Привіт
How are you?	Як ти?
...
```

### Завантаження датасету

🔗 **[Датасет на Google Drive](https://drive.google.com/drive/folders/1MZXBI_eIP19__E9oV3w1MwPnI3w2wavr?usp=sharing)**

- `train.txt` - тренувальна вибірка
- `val.txt` - валідаційна вибірка

## 🎓 Тренування

### Стратегія тренування (v2 - Aggressive)

1. **Двостороння трансляція**: На кожному кроці модель навчається перекладати в обидві сторони (EN→UA та UA→EN)
2. **Warmup**: Лінійне збільшення LR на перших 1000 кроків
3. **Gradient Accumulation**: Накопичення градієнтів на 16 кроків для ефективного використання пам'яті
4. **Mixed Precision Training**: Використання AMP для прискорення та економії пам'яті
5. **ReduceLROnPlateau**: Зменшення LR при плато валідаційної loss

### Логування

Логи тренування зберігаються в `training_log_aggressive_v2.csv`:

```
Epoch,Step,Avg_Loss_500,Avg_Acc_500,LR,Val_Loss,Val_Acc
1,500,3.45,0.42,5e-4,2.89,0.54
...
```

## 📈 Результати

### Метрики валідації (Епоха 10)

Детальні результати див. у `training_log_aggressive_v2.csv`.

Модель демонструє поступове покращення:

- ✅ Зменшення loss на валідації
- ✅ Зростання точності (accuracy) на обох наборах
- ✅ Стабільне тренування з warmup та LR scheduling
- ✅ Значне покарщення в перекладі (візуально), оскільки тепер розуміє більше структуру і вже може переклдаати майже правильно прості фрази, а не видавати не зрозумілий переклад, як було в першій версії і на менших епохах

## 🔧 Вдосконалення та розширення

Можливі напрями розвитку:

- [ ] Збільшення датасету (або в моєму завантажити з сайту більший)
- [ ] Експорт у ONNX для інференсу
- [ ] Додавання beam search для генерації
- [ ] Інтеграція з веб-інтерфейсом
- [ ] Кількісна оптимізація (quantization)
- [ ] Дотренувати ще більше модель, оскільки за тиждень комбінуючи GPU Kaggle і GPU локально вдалося лише натренувати 10 епох. Але вже значний результат і потенційно видно що є куди ще падати loss.

## 📝 Ліцензія

Цей проект використовує датасет від **ParaCrawl** під ліцензією CC-BY 4.0.

---

**Останнє оновлення**: Лютий 2026
**Версія**: 2.0 (Aggressive Training)
