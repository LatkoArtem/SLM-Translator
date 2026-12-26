"""Tests of the model, the tokenizer and the training loop. They run on a CPU without the real weights.

    python -m unittest -v
"""
import contextlib
import csv
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn

import demo
import train
from slm.bpe import BASE_VOCAB, BOS_IDX, EOS_IDX, ID_2EN, ID_2UA, PAD_IDX, VOCAB, decode_one, encode_one
from slm.model import BASE, Transformer, init_weights
from translate import WEIGHTS, predict

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(2)  # the test models are tiny: more threads only wait for each other on a busy machine


def tiny(**kw):
    torch.manual_seed(0)
    return Transformer(vocab_size=VOCAB, **dict(demo.TINY, **kw)).eval()


class Model(unittest.TestCase):
    def test_parameter_count_matches_notebook(self):
        # The notebook prints "Model created with 84282918 parameters." in cell In [26]
        # and "Total Model Vocab Size: 29222" in cell In [24].
        self.assertEqual(VOCAB, 29222)
        self.assertEqual(BASE_VOCAB, 29219)
        model = Transformer(vocab_size=VOCAB, **BASE)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 84_282_918)

    def test_forward_shape(self):
        model = Transformer(vocab_size=VOCAB, **BASE).eval()
        src = torch.randint(0, BASE_VOCAB, (2, 11))
        tgt = torch.randint(0, BASE_VOCAB, (2, 7))
        with torch.no_grad():
            logits = model(src, tgt, PAD_IDX)
        self.assertEqual(tuple(logits.shape), (2, 7, VOCAB))
        self.assertTrue(torch.isfinite(logits).all())

    def test_decoder_does_not_see_the_future(self):
        model = tiny()
        src = torch.randint(0, BASE_VOCAB, (1, 9))
        a = torch.randint(0, BASE_VOCAB, (1, 8))
        b = a.clone()
        b[0, 5:] = torch.randint(0, BASE_VOCAB, (3,))  # only tokens 5, 6, 7 differ
        with torch.no_grad():
            la, lb = model(src, a, PAD_IDX), model(src, b, PAD_IDX)
        self.assertTrue(torch.allclose(la[:, :5], lb[:, :5], atol=1e-6), 'positions 0-4 changed')
        self.assertFalse(torch.allclose(la[:, 5:], lb[:, 5:], atol=1e-6))

    def test_padding_of_the_source_is_ignored(self):
        model = tiny()
        src = torch.randint(0, BASE_VOCAB, (1, 9))
        padded = torch.cat([src, torch.full((1, 6), PAD_IDX)], dim=1)
        tgt = torch.randint(0, BASE_VOCAB, (1, 5))
        with torch.no_grad():
            self.assertTrue(torch.allclose(model(src, tgt, PAD_IDX), model(padded, tgt, PAD_IDX), atol=1e-5))


class Tokenizer(unittest.TestCase):
    def test_round_trip(self):
        for s in ["How are you?", "Як справи?", "Ціна: 1 500,50 грн & $1,200", "emoji 🙂", ""]:
            ids = encode_one(s)
            self.assertEqual((ids[0], ids[-1]), (BOS_IDX, EOS_IDX))
            self.assertTrue(all(0 <= i < BASE_VOCAB for i in ids))
            self.assertEqual(decode_one(ids), s)

    def test_merges_shorten_text(self):
        s = "Я люблю зелений чай."
        self.assertLess(len(encode_one(s)), len(s.encode('utf-8')) // 2)


class Training(unittest.TestCase):
    def test_small_model_learns_six_pairs_by_heart(self):
        """train.fit on six made-up pairs of token sequences, then greedy decoding gives them back.

        A vocabulary of 40 instead of 29,222 keeps it fast. demo.py does the same with real sentences.
        """
        torch.manual_seed(0)
        V, BOS, EOS = 40, 1, 2
        src = torch.randint(3, V, (6, 7))
        tgt = torch.cat([torch.full((6, 1), BOS), torch.randint(3, V, (6, 5)), torch.full((6, 1), EOS)], 1)
        batch = {'in_sentences': src, 'out_sentences': tgt}
        model = Transformer(vocab_size=V, **dict(demo.TINY, dropout=0.0))
        model.apply(init_weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4, betas=(0.9, 0.98), eps=1e-9)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1)
        criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=0.1)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            _, acc = train.fit(model, optimizer, scheduler, criterion, torch.amp.GradScaler('cpu', enabled=False),
                               [batch], [batch], num_epochs=1, steps_per_epoch=200, accum_steps=1, lr=1e-2,
                               warmup_steps=20, print_every=10**6, val_batches=1)
        self.assertEqual(acc, 1.0)
        out = tgt[:, :1]
        with torch.no_grad():
            for _ in range(tgt.shape[1] - 1):
                out = torch.cat([out, model(src, out, PAD_IDX)[:, -1:].argmax(-1)], dim=1)
        self.assertTrue(torch.equal(out, tgt))


class Scripted(nn.Module):
    """Stands in for the model: gives the tokens of a fixed answer one by one and remembers its input."""

    def __init__(self, answer):
        super().__init__()
        self.answer = encode_one(answer)[1:]  # without BOS, with EOS
        self.unused = nn.Parameter(torch.zeros(1))  # predict asks for the device of the parameters

    def forward(self, src, tgt, pad):
        self.src = src[0].tolist()
        n = tgt.shape[1]
        return nn.functional.one_hot(torch.tensor([(self.answer * 9)[:n]]), VOCAB).float()


class Translation(unittest.TestCase):
    def test_greedy_decoding(self):
        for direction, tag in (('en2ua', ID_2UA), ('ua2en', ID_2EN)):
            model = Scripted("Я вдома.")
            self.assertEqual(predict(model, "I am at home.", direction), "Я вдома.")  # stops at EOS
            self.assertEqual(model.src, [tag] + encode_one("I am at home."))
        self.assertEqual(predict(Scripted("Я вдома."), "I am at home.", max_len=1), decode_one(encode_one("Я вдома.")[1:2]))


class Commands(unittest.TestCase):
    def test_train_resume_and_eval(self):
        """train.py saves a checkpoint, --resume goes on from it, --eval scores it. A small model on the demo pairs."""
        small = dict(d_model=16, num_heads=2, dim_ff=32, num_layers=1, max_len=32)

        def run(*args):
            out = io.StringIO()
            argv = ['train.py', '--train', str(demo.PAIRS), '--val', str(demo.PAIRS), '--out', tmp, '--steps', '2',
                    '--accum', '1', '--batch-size', '2', '--val-batches', '2', *map(str, args)]
            with (mock.patch.dict(train.BASE, small), mock.patch.object(sys, 'argv', argv),
                  mock.patch('torch.cuda.is_available', return_value=False),
                  contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO())):
                train.main()
            return out.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            files = [Path(tmp, f'checkpoint_aggressive_ep{n}.pth') for n in (1, 2)]
            run('--epochs', 1)
            # With a learning rate of 0 the second epoch changes nothing, so the weights must be the saved ones.
            self.assertIn('Resumed after epoch 1.', run('--epochs', 2, '--lr', 0, '--resume', files[0]))
            one, two = (torch.load(f, weights_only=True) for f in files)
            ends = [r for r in csv.reader(Path(tmp, 'training_log.csv').read_text().splitlines()) if r[1] == 'END']
            scored = run('--eval', files[0])

        self.assertEqual([r[0] for r in ends], ['1', '2'])  # epoch 1 is not repeated
        self.assertEqual((one['epoch'], two['epoch']), (1, 2))
        for k, v in one['model_state_dict'].items():
            self.assertTrue(torch.equal(v, two['model_state_dict'][k]), k)
        steps = [c['optimizer_state_dict']['state'][0]['step'].item() for c in (one, two)]
        self.assertEqual(steps, [2, 4])  # the optimizer goes on too
        self.assertEqual([c['scheduler_state_dict']['last_epoch'] for c in (one, two)], [1, 2])
        self.assertIn(f"Val loss {one['val_loss']:.4f}, val token accuracy {one['val_acc']:.2%}", scored)

    def test_translate_without_weights_says_what_is_missing(self):
        r = subprocess.run([sys.executable, 'translate.py', '--weights', 'missing.pth', 'Hello'], cwd=ROOT,
                           capture_output=True, text=True, encoding='utf-8')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('No weights at missing.pth', r.stderr)
        self.assertIn('python demo.py', r.stderr)

    @unittest.skipUnless(WEIGHTS.is_file(), 'the real weights are not downloaded')
    def test_real_weights_fit_the_model(self):
        model = Transformer(vocab_size=VOCAB, **BASE)
        model.load_state_dict(torch.load(WEIGHTS, map_location='cpu', weights_only=True))


if __name__ == '__main__':
    unittest.main()
