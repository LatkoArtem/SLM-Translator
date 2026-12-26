"""Demo without the real weights: trains a tiny model on 40 invented pairs, then translates them.

It checks that the tokenizer, the model, the training loop and greedy decoding work together.
It is not a translator: the model learns these 40 sentences by heart and knows nothing else.

    python demo.py
"""
import argparse
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import train
from slm.bpe import BASE_VOCAB, MAPPING, PAD_IDX, VOCAB, encode
from slm.model import Transformer, init_weights
from translate import predict

PAIRS = Path(__file__).resolve().parent / 'data' / 'demo_pairs.tsv'
# The same classes as the real model, only smaller: the real one has d_model 512, 8 heads, 6 + 6 layers.
TINY = dict(d_model=64, num_heads=4, dim_ff=256, num_layers=2, max_len=128, dropout=0.1)
UNSEEN = "The cat is reading a book."


def cached(fn):
    """The notebook tokenizes every pair again each time it is drawn. Here the same 40 pairs come back often."""
    memo = {}

    def encode_cached(lines, mapping, vocab):
        for s in lines:
            if s not in memo:
                memo[s] = fn([s], mapping, vocab)[0]
        return [memo[s] for s in lines]
    return encode_cached


def train_tiny(pairs, steps, lr=2e-3, batch_size=8, seed=0):
    """Notebook training (train.fit) with the tiny sizes and one optimizer step per batch."""
    random.seed(seed)
    torch.manual_seed(seed)
    en, ua = map(list, zip(*pairs))
    enc = cached(encode)
    padded = 2 + max(len(enc([s], MAPPING, BASE_VOCAB)[0]) for s in en + ua)
    train_loader = DataLoader(train.TrainDataset(ua, en, MAPPING, BASE_VOCAB, padded, encode=enc),
                              batch_size=batch_size, shuffle=True, collate_fn=train.collate_fn)
    val_loader = DataLoader(train.ValDataset(ua, en, MAPPING, BASE_VOCAB, padded, encode=enc),
                            batch_size=batch_size, collate_fn=train.collate_fn)

    model = Transformer(vocab_size=VOCAB, **TINY)
    model.apply(init_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.98), eps=1e-9)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=0.1)
    scaler = torch.amp.GradScaler('cpu', enabled=False)
    train.fit(model, optimizer, scheduler, criterion, scaler, train_loader, val_loader,
              num_epochs=1, steps_per_epoch=steps, accum_steps=1, lr=lr, warmup_steps=steps // 10,
              print_every=max(1, steps // 4), val_batches=len(val_loader))
    return model


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--steps', type=train.positive, default=1200, help='training batches, default 1200')
    a.add_argument('--seed', type=int, default=0)
    a = a.parse_args()

    pairs = [l.rstrip('\n').split('\t') for l in PAIRS.read_text('utf-8').splitlines() if l.strip()]
    torch.set_num_threads(min(4, torch.get_num_threads()))
    start = time.time()
    model = train_tiny(pairs, a.steps, seed=a.seed)
    minutes = (time.time() - start) / 60
    n = sum(p.numel() for p in model.parameters())

    width = max(len(s) for p in pairs for s in p)
    rows, right = {}, {}
    for direction, col in (('en2ua', 0), ('ua2en', 1)):
        rows[direction] = [(p[col], predict(model, p[col], direction), p[1 - col]) for p in pairs]
        right[direction] = sum(out == want for _, out, want in rows[direction])

    print(f"\nDEMO, not the real model: {n:,} parameters, {a.steps} batches of training")
    print(f"on the {len(pairs)} invented pairs in data/demo_pairs.tsv, {minutes:.1f} min on CPU.")
    print("It learned these pairs by heart. This checks the code, not the quality of translation.\n")
    print(f"Exact matches: {right['en2ua']} of {len(pairs)} EN->UA, {right['ua2en']} of {len(pairs)} UA->EN")
    print(f"Not in the pairs: {UNSEEN} -> {predict(model, UNSEEN, 'en2ua')}")
    for direction, title in (('en2ua', 'EN -> UA'), ('ua2en', 'UA -> EN')):
        print(f"\n{title}")
        for src, out, want in rows[direction]:
            print(f"  {src:<{width}}  {'ok' if out == want else 'no'}  {out}")


if __name__ == '__main__':
    main()
