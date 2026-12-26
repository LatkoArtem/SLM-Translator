"""Numbers in README.md that come from the training log, and from val.txt and the weights if they are in model_v2/.

    python results/analyze.py > results/analysis.txt
"""
import csv
import random
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding='utf-8')

LOG = ROOT / 'model_v2' / 'training_log_aggressive_v2.csv'
VAL = ROOT / 'model_v2' / 'val.txt'
WEIGHTS = ROOT / 'model_v2' / 'transformer_aggressive_ep10.pth'
TRAIN_PAIRS = 8_739_427  # "Train Samples", printed by cell In [24]
STEPS, BATCH, ACCUM = 10_000, 16, 16  # cell In [23]

rows = list(csv.DictReader(LOG.open()))
ends = [r for r in rows if r['Step'] == 'END']
steps = [r for r in rows if r['Step'] != 'END']
epochs = len(ends)

print(f"Epochs in the log: {epochs}. Each is {STEPS:,} batches of {BATCH} pairs, one optimizer step per {ACCUM} batches.")
draws = epochs * STEPS * BATCH
print(f"Pairs drawn: {draws:,}, {draws / TRAIN_PAIRS:.1%} of the {TRAIN_PAIRS:,} training pairs. Optimizer steps: {epochs * STEPS // ACCUM:,}.")
print(f"Learning rates in the log: {sorted({r['LR'] for r in rows})}. The lower one is the warm-up of epoch 1.")

print("\nEpoch  val loss  val acc  train acc, last 500 batches")
for e in ends:
    last = [r for r in steps if r['Epoch'] == e['Epoch']][-1]
    acc = f"{float(e['Val_Acc']):.1%}" if e['Val_Acc'] else '   -'
    print(f"{e['Epoch']:>5}  {float(e['Val_Loss']):8.4f}  {acc:>7}  {float(last['Avg_Acc_500']):.1%}")

# Inside an epoch the accuracy of each 500 batches goes up and down. If two epochs see the same batches
# in the same order, the ups and downs fall on the same steps.
by_epoch = {}
for r in steps:
    by_epoch.setdefault(int(r['Epoch']), []).append(float(r['Avg_Acc_500']))
by_epoch[2] = by_epoch[2][8:]  # epoch 2 was started twice; the first 8 rows are the try that stopped


def wiggle(v):
    """What is left after the straight trend of the epoch is taken away."""
    xs = range(len(v))
    slope, cut = st.linear_regression(xs, v)
    return [y - (cut + slope * x) for x, y in zip(xs, v)]


w = {e: wiggle(v) for e, v in by_epoch.items()}
print("\nCorrelation of the ups and downs inside epochs")
print("      " + "".join(f"{e:>6}" for e in w))
for a in w:
    print(f"{a:>6}" + "".join(f"{st.correlation(w[a], w[b]):6.2f}" for b in w))
loss = {e: [float(r['Avg_Loss_500']) for r in steps if r['Epoch'] == e] for e in ('6', '7')}
print(f"Training loss, last 500 batches of epoch 6: {loss['6'][-1]:.4f}; first 500 batches of epoch 7: {loss['7'][0]:.4f}")

if VAL.is_file():
    size = [len(l.strip()) for l in VAL.open('rb')]
    long = [s for s in size if s > 2000]
    print(f"\nLines of val.txt over 2,000 bytes: {len(long) / len(size):.1%} of the lines, {sum(long) / sum(size):.0%} of the bytes.")

    # One training step of the notebook: how much of it is the tokenizer
    import torch
    import train
    from slm.bpe import BASE_VOCAB, MAPPING, PAD_IDX, VOCAB
    from slm.model import BASE, Transformer
    en, ua = train.read_input_data(VAL)
    random.seed(0)
    chosen, n = random.sample(range(len(en)), 20 * BATCH), 20
    data = train.TrainDataset([ua[i] for i in chosen], [en[i] for i in chosen], MAPPING, BASE_VOCAB)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Transformer(vocab_size=VOCAB, **BASE).to(device)
    tok = net = 0
    for b in range(n + 1):  # the first batch only warms up
        start = time.time()
        batch = train.collate_fn([data[i] for i in range((b % n) * BATCH, (b % n + 1) * BATCH)])
        ready = time.time()
        src, tgt = batch['in_sentences'].to(device), batch['out_sentences'].to(device)
        with torch.amp.autocast(device.type, enabled=device.type == 'cuda'):
            logits = model(src, tgt[:, :-1], PAD_IDX)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, VOCAB), tgt[:, 1:].reshape(-1), ignore_index=PAD_IDX)
        loss.backward()
        loss.item()  # waits for the GPU
        if b:
            tok, net = tok + ready - start, net + time.time() - ready
    print(f"One batch of {BATCH} random pairs, mean of {n}: tokenizer {tok / n:.2f} s, model forward and back {net / n:.2f} s on {device}.")

if WEIGHTS.is_file():
    import torch
    from slm.bpe import encode_one
    sd = torch.load(WEIGHTS, map_location='cpu', weights_only=True)
    pe = sd['encoder.positional_encoding'][0, :128].norm(dim=1)
    ids = sorted({i for s in ["How are you?", "Як справи?", "This is a book.", "Це книга."] for i in encode_one(s)})
    enc, dec = (sd[f'{k}.embedding.weight'][ids].norm(dim=1).mean().item() for k in ('encoder', 'decoder'))
    print(f"\n{WEIGHTS.name}: length of a position vector, mean of positions 0-127: {pe.mean():.1f}. "
          f"Length of a token vector, mean over the tokens of four short sentences: encoder {enc:.1f}, decoder {dec:.1f}.")
