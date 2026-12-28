"""Trains the translator the way the notebook does, cells In [19] to In [28].

    python train.py                     train on model_v2/train.txt, check on model_v2/val.txt
    python train.py --resume model_v2/checkpoint_aggressive_ep10.pth
    python train.py --eval model_v2/transformer_aggressive_ep10.pth   score saved weights only

Both directions are trained at once: every pair goes EN->UA or UA->EN at random.
"""
import argparse
import csv
import os
import random
from random import getrandbits
from typing import List, Union
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from slm.bpe import BASE_VOCAB, ID_2EN, ID_2UA, MAPPING, PAD_IDX, VOCAB, decode_one, encode
from slm.model import BASE, Transformer, init_weights

ROOT = Path(__file__).resolve().parent


def read_input_data(filename: Union[str, Path]) -> List[str]:
    X, y = [], []
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            parts = line.split("\t")
            if len(parts) != 2: continue
            eng, ua = parts
            X.append(eng)
            y.append(ua)

    return X, y


class TrainDataset(Dataset):
    def __init__(self, ua_sentences, eng_sentences, mapping_dict, base_vocab_size, padded_seq_len=128, encode=encode):
        self.X = ua_sentences
        self.y = eng_sentences
        self.mapping = mapping_dict
        self.vocab_size = base_vocab_size
        self.padded_seq_len = padded_seq_len
        self.encode = encode  # demo.py passes a cached copy

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        direction = getrandbits(1)
        en_seq = torch.tensor(self.encode([self.y[idx]], self.mapping, self.vocab_size)[0], dtype=torch.long)
        ua_seq = torch.tensor(self.encode([self.X[idx]], self.mapping, self.vocab_size)[0], dtype=torch.long)

        if direction == 0:
            lang_token = torch.tensor([ID_2UA], dtype=torch.long)
            in_sentence = torch.cat([lang_token, en_seq])
            out_sentence = ua_seq
        else:
            lang_token = torch.tensor([ID_2EN], dtype=torch.long)
            in_sentence = torch.cat([lang_token, ua_seq])
            out_sentence = en_seq

        in_sentence = in_sentence[:self.padded_seq_len]
        out_sentence = out_sentence[:self.padded_seq_len]

        pad_len_in = self.padded_seq_len - in_sentence.numel()
        if pad_len_in > 0:
            in_sentence = F.pad(in_sentence, (0, pad_len_in), value=PAD_IDX)

        pad_len_out = self.padded_seq_len - out_sentence.numel()
        if pad_len_out > 0:
            out_sentence = F.pad(out_sentence, (0, pad_len_out), value=PAD_IDX)

        return {"in_sentence": in_sentence, "out_sentence": out_sentence}


class ValDataset(Dataset):
    """EN->UA only, as in the notebook."""

    def __init__(self, ua_sentences, eng_sentences, mapping_dict, base_vocab_size, padded_seq_len=128, encode=encode):
        self.X = ua_sentences
        self.y = eng_sentences
        self.mapping = mapping_dict
        self.vocab_size = base_vocab_size
        self.padded_seq_len = padded_seq_len
        self.encode = encode  # demo.py passes a cached copy

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        en_seq = torch.tensor(self.encode([self.y[idx]], self.mapping, self.vocab_size)[0], dtype=torch.long)
        ua_seq = torch.tensor(self.encode([self.X[idx]], self.mapping, self.vocab_size)[0], dtype=torch.long)

        lang_token = torch.tensor([ID_2UA], dtype=torch.long)
        in_sentence = torch.cat([lang_token, en_seq])
        out_sentence = ua_seq

        in_sentence = in_sentence[:self.padded_seq_len]
        out_sentence = out_sentence[:self.padded_seq_len]

        if self.padded_seq_len - in_sentence.numel() > 0:
            in_sentence = F.pad(in_sentence, (0, self.padded_seq_len - in_sentence.numel()), value=PAD_IDX)
        if self.padded_seq_len - out_sentence.numel() > 0:
            out_sentence = F.pad(out_sentence, (0, self.padded_seq_len - out_sentence.numel()), value=PAD_IDX)

        return {"in_sentence": in_sentence, "out_sentence": out_sentence}


def collate_fn(batch):
    in_sentences = torch.stack([item["in_sentence"] for item in batch])
    out_sentences = torch.stack([item["out_sentence"] for item in batch])
    return {"in_sentences": in_sentences, "out_sentences": out_sentences}


def evaluate(model, iterator, criterion, limit_batches=200):
    """Loss and token accuracy with teacher forcing: is the most likely next token the right one."""
    model.eval()
    total_loss = 0
    total_correct = 0
    total_tokens = 0
    count = 0

    device = next(model.parameters()).device

    with torch.no_grad():
        pbar = tqdm(iterator, desc="Validating", total=limit_batches, leave=False)

        for i, batch in enumerate(pbar):
            if i >= limit_batches:
                break

            src = batch['in_sentences'].to(device, non_blocking=True)
            tgt = batch['out_sentences'].to(device, non_blocking=True)

            dec_input = tgt[:, :-1]
            targets = tgt[:, 1:]

            # The notebook writes autocast('cuda'). On a CPU that only prints a warning.
            with torch.amp.autocast(device.type, enabled=device.type == 'cuda'):
                logits = model(src, dec_input, PAD_IDX)
                loss = criterion(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))

                pred = logits.argmax(dim=-1)
                mask = targets != PAD_IDX
                correct = (pred == targets) & mask

                total_correct += correct.sum().item()
                total_tokens += mask.sum().item()

            total_loss += loss.item()
            count += 1

    avg_loss = total_loss / count
    avg_acc = total_correct / total_tokens if total_tokens > 0 else 0.0

    return avg_loss, avg_acc


def fit(model, optimizer, scheduler, criterion, scaler, train_dataloader, val_dataloader, *,
        start_epoch=0, num_epochs=15, steps_per_epoch=10000, accum_steps=16, lr=5e-4, clip_grad=1.0,
        warmup_steps=1000, print_every=500, val_batches=200, log_filename=None, save_dir=None):
    """The training loop of cell In [28]. An epoch here is steps_per_epoch batches, not a pass over the data."""
    device = next(model.parameters()).device

    if log_filename and not os.path.exists(log_filename):
        with open(log_filename, 'w', newline='') as f:
            csv.writer(f).writerow(["Epoch", "Step", "Avg_Loss_500", "Avg_Acc_500", "LR", "Val_Loss", "Val_Acc"])

    torch.manual_seed(42 + start_epoch)
    random.seed(42 + start_epoch)

    train_iter = iter(train_dataloader)
    val_loss = val_acc = None

    for epoch in range(start_epoch, num_epochs):
        model.train()
        total_loss = 0
        interval_loss = 0

        total_correct = 0
        total_tokens = 0
        interval_correct = 0
        interval_tokens = 0

        pbar = tqdm(range(steps_per_epoch), desc=f"Epoch {epoch+1}/{num_epochs}")

        for step in pbar:
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_dataloader)
                batch = next(train_iter)

            src = batch['in_sentences'].to(device, non_blocking=True)
            tgt = batch['out_sentences'].to(device, non_blocking=True)

            dec_input = tgt[:, :-1]
            targets = tgt[:, 1:]

            global_step = epoch * steps_per_epoch + step
            if global_step < warmup_steps:
                lr_scale = min(1.0, float(global_step + 1) / warmup_steps)
                for pg in optimizer.param_groups:
                    pg['lr'] = lr * lr_scale

            with torch.amp.autocast(device.type, enabled=device.type == 'cuda'):
                logits = model(src, dec_input, PAD_IDX)
                loss = criterion(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
                loss = loss / accum_steps

                with torch.no_grad():
                    pred = logits.argmax(dim=-1)
                    mask = targets != PAD_IDX
                    correct = (pred == targets) & mask
                    num_correct = correct.sum().item()
                    num_total = mask.sum().item()
                    total_correct += num_correct
                    total_tokens += num_total
                    interval_correct += num_correct
                    interval_tokens += num_total

            scaler.scale(loss).backward()

            real_step_loss = loss.item() * accum_steps
            total_loss += real_step_loss
            interval_loss += real_step_loss

            if (step + 1) % accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            if (step + 1) % print_every == 0:
                avg_interval_loss = interval_loss / print_every
                avg_interval_acc = interval_correct / interval_tokens if interval_tokens > 0 else 0.0
                current_lr = optimizer.param_groups[0]['lr']
                pbar.write(f"Step {step+1}: Loss = {avg_interval_loss:.4f} | Acc = {avg_interval_acc:.2%} | LR = {current_lr:.8f}")
                if log_filename:
                    with open(log_filename, 'a', newline='') as f:
                        csv.writer(f).writerow([epoch+1, step+1, avg_interval_loss, avg_interval_acc, current_lr, "", ""])
                interval_loss = 0
                interval_correct = 0
                interval_tokens = 0

            current_acc = total_correct / total_tokens if total_tokens > 0 else 0.0
            pbar.set_postfix(loss=f"{real_step_loss:.4f}", acc=f"{current_acc:.2%}", lr=f"{optimizer.param_groups[0]['lr']:.6f}")

        avg_train_loss = total_loss / steps_per_epoch
        avg_train_acc = total_correct / total_tokens if total_tokens > 0 else 0.0

        val_loss, val_acc = evaluate(model, val_dataloader, criterion, limit_batches=val_batches)
        print(f"Epoch {epoch+1}: train loss {avg_train_loss:.4f}, train acc {avg_train_acc:.2%}, "
              f"val loss {val_loss:.4f}, val acc {val_acc:.2%}")

        if log_filename:
            with open(log_filename, 'a', newline='') as f:
                csv.writer(f).writerow([epoch+1, "END", "", "", optimizer.param_groups[0]['lr'], val_loss, val_acc])

        scheduler.step(val_loss)

        if save_dir:
            torch.save(model.state_dict(), Path(save_dir) / f"transformer_aggressive_ep{epoch+1}.pth")
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc
            }
            torch.save(checkpoint, Path(save_dir) / f"checkpoint_aggressive_ep{epoch+1}.pth")

    return val_loss, val_acc


def load_weights(model, path, device):
    """Takes a plain state_dict (transformer_*.pth) or a full checkpoint (checkpoint_*.pth)."""
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state.get('model_state_dict', state))
    return state


def positive(text):
    """An argparse type for counts: with 0 batches there is nothing to average."""
    if int(text) < 1:
        raise argparse.ArgumentTypeError('must be at least 1')
    return int(text)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--train', default=ROOT / 'model_v2/train.txt', type=Path)
    a.add_argument('--val', default=ROOT / 'model_v2/val.txt', type=Path)
    a.add_argument('--out', default=ROOT / 'model_v2', type=Path, help='where weights, checkpoints and the log go')
    a.add_argument('--resume', type=Path, help='full checkpoint to continue from')
    a.add_argument('--eval', type=Path, metavar='WEIGHTS', help='only score these weights on the validation pairs')
    a.add_argument('--epochs', type=positive, default=15)
    a.add_argument('--steps', type=positive, default=10000, help='batches per epoch')
    a.add_argument('--batch-size', type=positive, default=16)
    a.add_argument('--accum', type=positive, default=16, help='batches per optimizer step')
    a.add_argument('--lr', type=float, default=5e-4)
    a.add_argument('--val-batches', type=positive, default=200, help='validation batches, from the start of val.txt')
    a.add_argument('--workers', type=int, default=0, help='processes that tokenize, 0 as in the notebook')
    a = a.parse_args()

    for f in [a.val] + ([] if a.eval else [a.train]):
        if not f.is_file():
            raise SystemExit(f"No file {f}. It must hold one pair per line: English, a tab, Ukrainian. See README.md.")

    torch.manual_seed(42)
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.type == 'cuda'

    X_val_raw, y_val_raw = read_input_data(a.val)
    n_val = len(X_val_raw)
    # evaluate() reads only the first val_batches batches and the loader does not shuffle, so the rest is never used
    X_val_raw, y_val_raw = X_val_raw[:a.val_batches * a.batch_size], y_val_raw[:a.val_batches * a.batch_size]
    val_dataset = ValDataset(y_val_raw, X_val_raw, MAPPING, BASE_VOCAB, BASE['max_len'])
    val_dataloader = DataLoader(val_dataset, batch_size=a.batch_size, shuffle=False, collate_fn=collate_fn,
                                num_workers=a.workers, pin_memory=cuda)

    model = Transformer(vocab_size=VOCAB, **BASE).to(device)
    print(f"Device: {device}. Model created with {sum(p.numel() for p in model.parameters())} parameters.")
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=0.1)

    if a.eval:
        load_weights(model, a.eval, device)
        batches = list(tqdm(val_dataloader, desc="Tokenizing"))  # once, then look at lengths and score
        src = torch.cat([b['in_sentences'] for b in batches])
        tgt = torch.cat([b['out_sentences'] for b in batches])
        print(f"{a.eval.name}: the first {len(src)} of {n_val} pairs in {a.val.name}, EN->UA")
        print(f"Mean length in tokens: source {(src != PAD_IDX).sum(1).float().mean():.1f} with the language token, "
              f"target {(tgt != PAD_IDX).sum(1).float().mean():.1f} with BOS and EOS")
        print(f"Reach the limit of {BASE['max_len']} tokens and lose the rest: "
              f"{(src[:, -1] != PAD_IDX).float().mean():.1%} of sources, {(tgt[:, -1] != PAD_IDX).float().mean():.1%} of targets")
        targets = tgt[:, 1:][tgt[:, 1:] != PAD_IDX]
        token, count = torch.mode(targets).values.item(), (targets == torch.mode(targets).values).sum().item()
        print(f"The most common target token, {token} {decode_one([token])!r}, is {count / len(targets):.2%} of the targets: "
              f"the accuracy of always guessing it")
        loss, acc = evaluate(model, batches, criterion, limit_batches=a.val_batches)
        print(f"Val loss {loss:.4f}, val token accuracy {acc:.2%}")
        return

    X_raw, y_raw = read_input_data(a.train)
    print(f"Train samples: {len(X_raw)}. Validation samples: {n_val}, the first {len(X_val_raw)} are scored.")
    train_dataset = TrainDataset(y_raw, X_raw, MAPPING, BASE_VOCAB, BASE['max_len'])
    train_dataloader = DataLoader(train_dataset, batch_size=a.batch_size, shuffle=True, collate_fn=collate_fn,
                                  num_workers=a.workers, pin_memory=cuda)

    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4, betas=(0.9, 0.98), eps=1e-9)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1)
    scaler = torch.amp.GradScaler(device.type, enabled=cuda)

    start_epoch = 0
    if a.resume:
        checkpoint = load_weights(model, a.resume, device)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch']
        print(f"Resumed after epoch {start_epoch}.")
    else:
        model.apply(init_weights)

    a.out.mkdir(parents=True, exist_ok=True)
    fit(model, optimizer, scheduler, criterion, scaler, train_dataloader, val_dataloader,
        start_epoch=start_epoch, num_epochs=a.epochs, steps_per_epoch=a.steps, accum_steps=a.accum, lr=a.lr,
        val_batches=a.val_batches, log_filename=a.out / 'training_log.csv', save_dir=a.out)


if __name__ == '__main__':
    main()
