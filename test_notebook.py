"""Runs the notebook's own cells next to the scripts and checks that both do the same.

The cells that read train.txt and load the checkpoint are not run: data and weights are not in the repository.
"""
import ast
import contextlib
import csv
import inspect
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

import demo
import train
from slm import bpe, model as script
from slm.bpe import BASE_VOCAB, ID_2EN, ID_2UA, MAPPING, PAD_IDX, VOCAB

ROOT = Path(__file__).resolve().parent
NB = ROOT / 'model_v2' / 'slm-translator-2v-plus.ipynb'


def notebook():
    """Code cells by execution count, In [1] -> cells[1]."""
    cells = json.loads(NB.read_text('utf-8'))['cells']
    return {c['execution_count']: ''.join(c['source']) for c in cells if c['cell_type'] == 'code'}


CELLS = notebook()


def run_cells():
    ns = {}
    for n in list(range(1, 23)) + [27]:  # imports, model, tokenizer, datasets, evaluate
        exec(CELLS[n], ns)
    tree = ast.parse(CELLS[26])  # In [26] also loads the checkpoint, so only init_weights is taken
    exec(ast.get_source_segment(CELLS[26], next(f for f in tree.body if getattr(f, 'name', '') == 'init_weights')), ns)
    ns.update(ID_2UA=ID_2UA, ID_2EN=ID_2EN, PAD_IDX=PAD_IDX)  # set by In [24] from the same mapping
    return ns


NS = run_cells()


class SameAsNotebook(unittest.TestCase):
    def test_same_model_and_outputs(self):
        sizes = (VOCAB, 512, 8, 2048, 6, 128, 0.1)  # In [23] and In [26]
        a, b = NS['Transformer'](*sizes).eval(), script.Transformer(vocab_size=VOCAB, **script.BASE).eval()
        self.assertEqual({k: v.shape for k, v in a.state_dict().items()}, {k: v.shape for k, v in b.state_dict().items()})
        self.assertEqual(sum(p.numel() for p in a.parameters()), 84_282_918)
        for (k, x), y in zip(a.named_buffers(), b.buffers()):  # positional encodings are buffers: computed, not loaded
            self.assertTrue(torch.equal(x, y), k)
        a.load_state_dict(b.state_dict())
        src, tgt = torch.randint(0, BASE_VOCAB, (2, 12)), torch.randint(0, BASE_VOCAB, (2, 9))
        src[1, 8:] = PAD_IDX
        with torch.no_grad():
            self.assertTrue(torch.equal(a(src, tgt, PAD_IDX), b(src, tgt, PAD_IDX)))

    def test_same_tokenizer(self):
        mapping = NS['read_mapping_dict_from_json'](bpe.MAPPING_FILE)
        self.assertEqual(max(mapping) + 1, 29219)  # Base Vocab, printed by In [24]
        lines = ["See you on Monday.", "Побачимося в понеділок.", "a  b\tc 🙂"]
        ids = NS['encode'](lines, mapping, BASE_VOCAB)
        self.assertEqual(ids, bpe.encode(lines, MAPPING, BASE_VOCAB))
        self.assertEqual(NS['decode'](ids, mapping, BASE_VOCAB), bpe.decode(ids, MAPPING, BASE_VOCAB))

    def test_same_settings_and_first_weights(self):
        """What train.py gives to train.fit against cells In [23], [25] and [26]: sizes, data loading, loss, optimizer, weights."""
        ns = dict(NS, vocab_size_real=VOCAB)
        exec(CELLS[23], ns)
        sizes = ('d_model', 'num_heads', 'dim_ff', 'num_layers', 'dropout')
        self.assertEqual(dict({k: ns[k] for k in sizes}, max_len=ns['PADDED_LEN']), script.BASE)
        small = dict(d_model=32, num_heads=4, dim_ff=64, num_layers=1)  # the same code, but quick
        ns.update(small)
        old, signature = os.getcwd(), inspect.signature(train.fit)
        with (tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()),
              mock.patch('torch.cuda.is_available', return_value=False), mock.patch.dict(train.BASE, small),
              mock.patch.object(sys, 'argv', ['train.py', '--train', str(demo.PAIRS), '--val', str(demo.PAIRS), '--out', tmp]),
              mock.patch.object(train, 'fit') as fit):
            os.chdir(tmp)  # there is no checkpoint here, so the cell starts from new weights
            try:
                torch.manual_seed(42)  # In [1]
                exec(CELLS[26], ns)
                train.main()
            finally:
                os.chdir(old)
        a = signature.bind(*fit.call_args.args, **fit.call_args.kwargs)
        a.apply_defaults()
        a = a.arguments

        for (k, x), y in zip(ns['model'].state_dict().items(), a['model'].state_dict().values()):
            self.assertTrue(torch.equal(x, y), k)
        self.assertIs(type(ns['optimizer']), type(a['optimizer']))
        self.assertEqual(ns['optimizer'].defaults, a['optimizer'].defaults)
        self.assertEqual(ns['scheduler'].state_dict(), a['scheduler'].state_dict())
        self.assertEqual((ns['criterion'].ignore_index, ns['criterion'].label_smoothing),
                         (a['criterion'].ignore_index, a['criterion'].label_smoothing))
        for name, arg in dict(START_EPOCH='start_epoch', NUM_EPOCHS='num_epochs', MAX_STEPS_PER_EPOCH='steps_per_epoch',
                              ACCUM_STEPS='accum_steps', LR='lr', CLIP_GRAD='clip_grad').items():
            self.assertEqual(ns[name], a[arg], name)
        self.assertIn(f"PRINT_EVERY = {a['print_every']}\n", CELLS[28])
        for loader, sampler in (('train_dataloader', RandomSampler), ('val_dataloader', SequentialSampler)):
            self.assertEqual(a[loader].batch_size, ns['BATCH_SIZE'])
            self.assertEqual(a[loader].dataset.padded_seq_len, ns['PADDED_LEN'])
            self.assertIsInstance(a[loader].sampler, sampler)

    def test_same_training_step_by_step(self):
        """Cell In [28] and train.fit on the same tiny model and data end with the same weights."""
        pairs = [l.split('\t') for l in demo.PAIRS.read_text('utf-8').splitlines()[:6]]
        en, ua = map(list, zip(*pairs))

        def setup(ds_train, ds_val, make, init, collate):
            torch.manual_seed(0)
            m = make(VOCAB, 32, 4, 64, 1, 32, 0.1)
            m.apply(init)
            opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=1e-4, betas=(0.9, 0.98), eps=1e-9)
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=1)
            tl = DataLoader(ds_train(ua, en, MAPPING, BASE_VOCAB, 32), batch_size=2, shuffle=True, collate_fn=collate)
            vl = DataLoader(ds_val(ua, en, MAPPING, BASE_VOCAB, 32), batch_size=2, shuffle=False, collate_fn=collate)
            return m, opt, sched, tl, vl

        crit = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=0.1)
        cell = CELLS[28].replace('PRINT_EVERY = 500', 'PRINT_EVERY = 2')  # an epoch is 6 batches here
        self.assertNotEqual(cell, CELLS[28])
        LR = 1.0  # the cell warms up over 1000 steps, so the real rate is LR * step / 1000: big enough to see a change
        old = os.getcwd()
        quiet = io.StringIO()  # the cell prints a progress bar
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
            os.chdir(tmp)
            try:
                m1, opt, sched, tl, vl = setup(NS['TrainDataset'], NS['ValDataset'], NS['Transformer'], NS['init_weights'], NS['collate_fn'])
                exec(cell, dict(NS, model=m1, optimizer=opt, scheduler=sched, criterion=crit, device=torch.device('cpu'),
                                     scaler=torch.amp.GradScaler('cpu', enabled=False),  # In [26] makes it for CUDA
                                     train_dataloader=tl, val_dataloader=vl, START_EPOCH=0, NUM_EPOCHS=2,
                                     MAX_STEPS_PER_EPOCH=6, ACCUM_STEPS=2, LR=LR, CLIP_GRAD=1.0, LOG_FILENAME='nb.csv'))
                m2, opt, sched, tl, vl = setup(train.TrainDataset, train.ValDataset, script.Transformer, script.init_weights, train.collate_fn)
                train.fit(m2, opt, sched, crit, torch.amp.GradScaler('cpu', enabled=False), tl, vl, num_epochs=2,
                          steps_per_epoch=6, accum_steps=2, lr=LR, print_every=2, log_filename='sc.csv')
                nb_log, sc_log = (list(csv.reader(Path(f).read_text().splitlines())) for f in ('nb.csv', 'sc.csv'))
            finally:
                os.chdir(old)

        self.assertEqual([r[1] for r in nb_log], ['Step'] + ['2', '4', '6', 'END'] * 2)
        self.assertEqual(len(nb_log), len(sc_log))
        self.assertEqual(nb_log[0], sc_log[0])
        for r1, r2 in zip(nb_log[1:], sc_log[1:]):  # training loss and accuracy, learning rate, validation loss and accuracy
            self.assertEqual(r1[:2], r2[:2])
            for name, x, y in zip(nb_log[0][2:], r1[2:], r2[2:]):
                self.assertEqual(x == '', y == '', name)
                if x:
                    self.assertAlmostEqual(float(x), float(y), places=6, msg=name)
        for (k, v1), v2 in zip(m1.state_dict().items(), m2.state_dict().values()):
            self.assertTrue(torch.allclose(v1, v2, atol=1e-6), k)


if __name__ == '__main__':
    unittest.main()
