<p>
<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/header.webp">
  <img src="assets/header-motion.webp" alt="SLM Translator: a binary star, a blue disc pulling light from an orange star, drawn with the project's own code" width="100%">
</picture>
</p>

An 84M-parameter Transformer for English and Ukrainian, written from scratch in PyTorch together with its tokenizer. It is my learning project: I wanted to build every part of a translation model myself, from bytes to the trained weights. I trained the model in a Jupyter notebook. The scripts here are the same code, checked against it.

It does not translate well yet. After 10 epochs of training it gets about one token in four right, and none of the 17 short test phrases is translated correctly. Below are its real answers and what the logs say about why the number is low.

| **26.7%** | **84,282,918** | **8,739,427** |
|---|---|---|
| token accuracy after epoch 10. Guessing one token every time gives 4.05% | parameters | training pairs. The model saw at most 18% of them |

Sources: the last row of [model_v2/training_log_aggressive_v2.csv](model_v2/training_log_aggressive_v2.csv), cells In [24] and In [26] of the [notebook](model_v2/slm-translator-2v-plus.ipynb), [results/analysis.txt](results/analysis.txt). With the published weights, `python train.py --eval` prints the same 26.66% again: [results/eval_ep10.txt](results/eval_ep10.txt).

A token is a piece of a word; a sentence here has about 25. Token accuracy means: the model is given the correct start of the translation and has to guess the next token. It is scored on 3,200 validation pairs, English to Ukrainian. The 4.05% comes from always guessing the most common token, the end mark. BLEU, the usual score for translation, was not measured.

<img src="assets/screens/demo.webp" alt="Output of python demo.py: a demo model with 5,846,694 parameters, trained for 4.7 minutes on 40 invented pairs, gives back 36 of 40 English to Ukrainian and 40 of 40 Ukrainian to English exactly. A sentence it has not seen gets an unrelated answer. Below are the first 12 pairs, all right" width="100%">

This is the demo, not the real model. Without the 338 MB of weights, `python demo.py` trains a model with the same code but 14 times fewer parameters on 40 invented pairs from [data/demo_pairs.tsv](data/demo_pairs.tsv), then translates them. It checks that the tokenizer, the model, the training loop and the decoding work together. Full output: [results/demo.txt](results/demo.txt).

<img src="assets/divider.webp" alt="" width="100%">

## What the real model answers

Six of the 17 short test phrases, with the weights after epoch 10. The model takes the most likely token at every step (greedy decoding). The last column is my translation of the answer.

| Input | Answer | What the answer means |
|---|---|---|
| How are you? | Як ви хочете? | How do you want? |
| Where are you? | Хто ти? | Who are you? |
| What is this? | Що ж? | So what? |
| We need help. | Ми надаємо інформацію. | We provide information. |
| I want to sleep. | Я хочу. | I want. |
| This is not true. | Це не був. | This was not (broken grammar) |

All 17 answers: [results/translate_ep10.txt](results/translate_ep10.txt). The model often keeps the first word right and then falls back on common phrases such as "Я хочу" (I want). The other direction is no better: "Я вдома." (I am at home) becomes "I think".

## How it works

```mermaid
flowchart LR
  A["Sentence<br/>and a language tag"]:::warm --> B["BPE<br/>29,219 tokens"]:::soft --> C["Encoder<br/>6 layers, 8 heads"]:::soft --> D["Decoder<br/>6 layers, 8 heads"]:::soft --> E["Translation<br/>one token at a time"]:::cool ~~~ F[" "]:::gap ~~~ G[" "]:::gap
  classDef warm fill:#0C0F18,stroke:#FF4A1C,color:#F4F6FF
  classDef soft fill:#0C0F18,stroke:#FFB35C,color:#F4F6FF
  classDef cool fill:#0C0F18,stroke:#2F6BFF,color:#F4F6FF
  classDef gap fill:none,stroke:none
```

1. **Tokens.** The text becomes UTF-8 bytes. Then 28,961 merges from [mapping_29218.json](model_v2/mapping_29218.json) join frequent pairs of bytes into longer pieces. This is byte-pair encoding, BPE. With the bytes and the start and end marks there are 29,219 tokens.
2. **Direction.** A tag in front of the sentence, `<2ua>` or `<2en>`, says which way to translate. One model learns both directions: each training pair goes one way at random.
3. **Encoder.** Six layers read the whole sentence at once. In each one, attention lets every token look at the others, then a small network works on each token. The vectors have 512 numbers, attention has 8 heads.
4. **Decoder.** Six more layers write the translation. Each new token can look at the tokens written before it and at the encoder output, not at the tokens after it.
5. **Output.** The decoder gives a score for each of the 29,222 tokens, the three tags included. `translate.py` takes the best one and repeats until the end mark or 60 tokens.

Attention, normalization, the encoder, the decoder and the tokenizer are written by hand. PyTorch gives only the basic blocks, such as `nn.Linear`, `nn.Embedding` and `nn.GELU`, and the optimizer. `torch.nn.Transformer` and tokenizer libraries are not used. The code is in [slm/model.py](slm/model.py) and [slm/bpe.py](slm/bpe.py), copied from the notebook without changes.

## Accuracy was still rising when training stopped

<img src="assets/val-accuracy.webp" alt="Validation accuracy by epoch: 15.1, 17.2, 18.6, 19.5, 21.9, 23.7, 25.4 and 26.7 per cent for epochs 3 to 10" width="100%">

Validation token accuracy, %, epochs 3 to 10. Epochs 1 and 2 were scored by loss only. Source: [model_v2/training_log_aggressive_v2.csv](model_v2/training_log_aggressive_v2.csv).

Why the number is low, as far as the log and the notebook show it. All figures: [results/analysis.txt](results/analysis.txt), made by [results/analyze.py](results/analyze.py).

- **Little training.** An epoch here is 10,000 batches of 16 pairs, not a pass over the data. Ten epochs drew 1.6 million pairs, 18% of the training file, and changed the weights 6,250 times.
- **Probably the same pairs again.** Inside an epoch the accuracy, logged every 500 batches, goes up and down. In epochs 3 to 6 it does so at the same steps (correlation 0.94 to 0.99), as if each of them read the same 160,000 pairs in the same order. The notebook does not show why. Epochs 6 to 10 were one run, so epoch 7 went on to new pairs. There the training loss jumps from 5.40 to 6.32, and the validation loss, which had stopped falling, drops from 6.43 to 5.95.
- **More training should still help.** In epoch 10 the accuracy on the last 500 training batches, 25.7%, is close to the validation one, 26.7%, so there is no sign of learning by heart.
- **A slow tokenizer.** Every pair is tokenized again each time it is drawn, by a Python loop over all 28,961 merges. That took more than 90% of the time of a batch when I measured it on a laptop with an RTX 3050. In the notebook one epoch took 7 to 9 hours. I planned 15 epochs and stopped the run at the start of the 11th.

## The scripts match the notebook

- The scripts build a model with 84,282,918 parameters, the number the notebook prints in cell In [26].
- With the published weights of epoch 10, `python train.py --eval` gives validation loss 5.5104 and token accuracy 26.66%. The last row of the log has 5.5104 and 0.26659.
- [test_notebook.py](test_notebook.py) runs the notebook's own cells next to the scripts. Both give the same outputs for the same weights and the same tokens for the same text. The training cell In [28] and `train.fit` write the same log and end with the same weights after two short epochs on the same data. `train.py` starts with the same settings and the same first weights as cells In [23] and In [26].

## Run it

Python 3.12. The demo needs no download.

```bash
git clone https://github.com/LatkoArtem/SLM-Translator
cd SLM-Translator
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python demo.py
```

In Git Bash on Windows the fourth line is `source .venv/Scripts/activate`. The demo takes about 5 minutes on a laptop CPU, longer if the computer is busy.

**The real model.** The weights are not in this repository. They are in a [Google Drive folder](https://drive.google.com/drive/folders/1FVG1atZa_lXwmCeT-WKd0ysxSK8Sn6EK) together with the checkpoints of every epoch: `transformer_aggressive_ep10.pth` is 338 MB. Download it into `model_v2/` by hand or with curl, then translate:

```bash
curl -L -o model_v2/transformer_aggressive_ep10.pth "https://drive.usercontent.google.com/download?id=1BuLbs2uKwrqJ0j1BizOnDAb9H4MGlxn8&export=download&confirm=t"
python translate.py "How are you?" "I am at home."
python translate.py --to en "Я вдома."
python translate.py
```

The last command translates the 17 test phrases. Without the weights `translate.py` stops and says where to get them. It runs on a CPU and uses a GPU if PyTorch finds one. On Windows `pip install -r requirements.txt` installs PyTorch without GPU support; for an NVIDIA GPU run `pip install torch==2.14.1+cu126 --index-url https://download.pytorch.org/whl/cu126` after it. The `+cu126` matters: without it pip keeps the version that is already installed.

**Scoring the weights again.** This needs `val.txt`, the validation pairs, one `English<TAB>Ukrainian` pair per line:

```bash
python train.py --eval model_v2/transformer_aggressive_ep10.pth --workers 4
```

The files `train.txt` and `val.txt` are not published. They were cut from pages of the open web, and some of the lines are spam and adult content. The numbers here were measured on them, and the output is saved. On a busy laptop CPU the scoring took 33 minutes ([results/eval_ep10.txt](results/eval_ep10.txt)). First it tokenizes the 3,200 pairs, then it scores them, and each part has a progress bar. `--workers` sets how many processes tokenize.

**Training.** `python train.py` repeats the training of the notebook with the same settings on your own `model_v2/train.txt` and `model_v2/val.txt` in the format above. The original `train.txt` had 6.1 GB, and all of it is read into memory. `--resume model_v2/checkpoint_aggressive_ep10.pth` continues from a checkpoint in the weights folder. All options: `python train.py --help`. A full training run was not repeated for this version. To check that it runs, saves a checkpoint and resumes from it, `train.py` was run twice for 40 batches on 2,000 pairs from `val.txt`: [results/train_smoke.txt](results/train_smoke.txt).

**The notebook** is [model_v2/slm-translator-2v-plus.ipynb](model_v2/slm-translator-2v-plus.ipynb). It ran on Kaggle and on a local GPU and expects `train.txt`, `val.txt` and the checkpoint in its own folder.

## Tests

```bash
python -m unittest -v
```

The tests need no weights and run on a CPU. On GitHub Actions they take about 10 seconds. They check that:

- the model has the right number of parameters and output shapes, the decoder cannot see the tokens after the current one, and padding of the source changes nothing;
- text comes back unchanged from the tokenizer, greedy decoding stops at the end mark, and a text longer than 128 tokens is cut with a warning;
- a small model learns six pairs by heart through `train.fit`;
- `train.py` saves a checkpoint, `--resume` goes on from it and `--eval` scores it;
- `translate.py` loads the weights and translates in the direction asked for, and `demo.py` runs from start to end on two pairs;
- the scripts and the notebook cells do the same (`test_notebook.py`, described above).

With the weights in `model_v2/`, one more test loads them. GitHub Actions runs the tests on every pull request.

## What it does not do yet

- **It does not translate well.** See the table above. Only greedy decoding is used, no beam search.
- **Only one direction is scored.** The validation pairs go English to Ukrainian. Ukrainian to English was trained but never measured. There is no separate test set.
- **The 26.7% may be slightly too high.** None of the 3,200 scored pairs is in the part of the training file I checked, the first 35%. But for 174 of them the English sentence is there with another translation. Output: [results/overlap.txt](results/overlap.txt).
- **Long texts are cut.** The model has room for 128 tokens. The rest of a longer text is not read, and `translate.py` prints a warning. In training and scoring the same limit cuts both sides of a pair: 2% of the scored pairs.
- **The positional encoding has a mistake.** Sine and cosine alternate over positions, not over the dimensions of the vector as in the original Transformer, so the vector of position 0 is all zeros. The token vectors are also added without the scaling by √512 that the original has. After training a position vector is about 15.5 long and a token vector on average 1.0 in the encoder and 2.0 in the decoder ([results/analysis.txt](results/analysis.txt)), so the position weighs more than the word. Whether this slows the training was not tested. The code keeps the mistake, because the published weights were trained with it.
- **The tokenizer misses some merges.** When a token stands twice in a row, the second one is not joined with what follows: `a a b` should become `a ab`, but it stays as three tokens. So some words are split into more pieces than needed. How much this costs was not measured. The code keeps this mistake too, because the published weights were trained with it.
- **Some code is missing.** The script that built `mapping_29218.json` and the one that made `train.txt` and `val.txt` are not in the repository.

## Data

The pairs come from the [ParaCrawl English-Ukrainian corpus](https://paracrawl.eu/news/item/17-english-ukrainian-bonus-parallel-corpus), which has 13,354,365 pairs in its clean version. `train.txt` and `val.txt` hold 9,199,900 together. How they were chosen and split is not recorded. The sentences come from websites, so some of them are spam or adult content. That is why the files are not linked here. ParaCrawl gives its packaging of the data [under CC0](https://paracrawl.eu/) and does not own the text itself.

## License

[MIT](LICENSE) for the code.
