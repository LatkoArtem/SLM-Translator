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
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn

import demo
import train
import translate
from slm.bpe import BASE_VOCAB, BOS_IDX, EOS_IDX, ID_2EN, ID_2UA, PAD_IDX, VOCAB, decode_one, encode_one
from slm.model import BASE, Transformer, init_weights
from translate import WEIGHTS, predict

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(2)  # the test models are tiny: more threads only wait for each other on a busy machine


def run(main, *args):
    """Calls main() of a script with these arguments, without a GPU, and returns what it prints."""
    out = io.TextIOWrapper(io.BytesIO(), encoding='utf-8')
    with (mock.patch.object(sys, 'argv', ['script.py', *map(str, args)]),
          mock.patch('torch.cuda.is_available', return_value=False),
          contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO())):
        main()
    out.seek(0)
    return out.read()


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
        self.encoder = SimpleNamespace(max_len=BASE['max_len'])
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

    def test_long_text_and_long_answer_are_cut(self):
        model, seen = tiny(), []  # 128 positions, like the real model
        with torch.no_grad():
            model.output_layer.bias[EOS_IDX] = -1e9  # this model never ends its answer
        model.register_forward_pre_hook(lambda _, args: seen.append(args))
        text = "The committee published its yearly report, and it lists many delays. " * 12
        for s, warning in ((text, 'the model reads only the first 128'), ("Hello.", '')):
            err, tokens = io.StringIO(), [ID_2UA] + encode_one(s)
            with contextlib.redirect_stderr(err):
                predict(model, s, max_len=1000)
            src, tgt, _ = seen[-1]
            self.assertEqual(src[0].tolist(), tokens[:128])
            self.assertEqual(tgt.shape[1], 128)
            self.assertIn(warning, err.getvalue())
            self.assertEqual(bool(warning), bool(err.getvalue()))


class Commands(unittest.TestCase):
    def test_translate(self):
        """translate.py loads both kinds of weight files and puts the tag of the asked language in front."""
        model = Scripted("Я вдома.")
        with tempfile.TemporaryDirectory() as tmp, mock.patch('translate.Transformer', return_value=model):
            f = Path(tmp, 'weights.pth')
            for i, (args, title, tag) in enumerate((((), 'EN->UA', ID_2UA), (('--to', 'en'), 'UA->EN', ID_2EN)), 1):
                state = {'unused': torch.full((1,), float(i))}
                torch.save(state if i == 1 else {'model_state_dict': state}, f)
                out = run(translate.main, '--weights', f, *args, 'Hello.')
                self.assertEqual(out, f"weights.pth, cpu, {title}\nHello.  ->  Я вдома.\n")
                self.assertEqual(model.src, [tag] + encode_one("Hello."))
                self.assertEqual(model.unused.item(), i)
            for bad in (0, 129):
                with self.assertRaises(SystemExit):
                    run(translate.main, '--weights', f, '--max-len', bad, 'Hello.')

    def test_demo(self):
        """demo.py from start to end, but two pairs and three batches. That is too short to learn, so the right
        answers are put in place of the model's own: this checks the directions and the count, not the learning."""
        two = demo.PAIRS.read_text('utf-8').splitlines()[:2]
        right = {}
        for en, ua in (line.split('\t') for line in two):
            right['en2ua', en], right['ua2en', ua] = ua, en

        def answer(model, text, direction):
            self.assertIsInstance(predict(model, text, direction), str)
            return right.get((direction, text), '')

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(demo, 'predict', answer):
            f = Path(tmp, 'two.tsv')
            f.write_text('\n'.join(two), 'utf-8')
            with mock.patch.object(demo, 'PAIRS', f):
                out = run(demo.main, '--steps', 3)
        self.assertIn('Step 3: Loss = ', out)
        self.assertIn('DEMO, not the real model: 5,846,694 parameters, 3 batches', out)
        self.assertIn('Exact matches: 2 of 2 EN->UA, 2 of 2 UA->EN', out)
        with self.assertRaises(SystemExit):  # nothing to average
            run(demo.main, '--steps', 0)

    def test_train_resume_and_eval(self):
        """train.py saves a checkpoint, --resume goes on from it, --eval scores it. A small model on the demo pairs."""
        small = dict(d_model=16, num_heads=2, dim_ff=32, num_layers=1, max_len=32)

        def train_py(*args):
            return run(train.main, '--train', demo.PAIRS, '--val', demo.PAIRS, '--out', tmp, '--steps', 2,
                       '--accum', 1, '--batch-size', 2, '--val-batches', 2, *args)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(train.BASE, small):
            files = [Path(tmp, f'checkpoint_aggressive_ep{n}.pth') for n in (1, 2)]
            train_py('--epochs', 1)
            # With a learning rate of 0 the second epoch changes nothing, so the weights must be the saved ones.
            self.assertIn('Resumed after epoch 1.', train_py('--epochs', 2, '--lr', 0, '--resume', files[0]))
            one, two = (torch.load(f, weights_only=True) for f in files)
            ends = [r for r in csv.reader(Path(tmp, 'training_log.csv').read_text().splitlines()) if r[1] == 'END']
            scored = train_py('--eval', files[0])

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
