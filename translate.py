"""Translates sentences with the trained weights. Greedy decoding, as in the old translator_test.py.

    python translate.py "How are you?" "I am at home."
    python translate.py --to en "Я вдома."
    python translate.py                   the 17 test sentences of translator_test.py

The weights are not in this repository. See README.md for where to get them.
"""
import argparse
import sys
from pathlib import Path

import torch

from slm.bpe import BOS_IDX, EOS_IDX, ID_2EN, ID_2UA, PAD_IDX, VOCAB, decode_one, encode_one
from slm.model import BASE, Transformer

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / 'model_v2' / 'transformer_aggressive_ep10.pth'
DRIVE = 'https://drive.google.com/drive/folders/1FVG1atZa_lXwmCeT-WKd0ysxSK8Sn6EK'

SENTENCES = [
    "How are you?", "Thank you very much.", "I do not know.", "What is this?", "See you later.",
    "This is a book.", "He is a good man.", "I have a problem.", "We need help.", "It is very important.",
    "Where are you?", "I am at home.", "What time is it?", "I want to sleep.",
    "No problem.", "I cannot do this.", "This is not true.",
]


def predict(model, text: str, direction: str = "en2ua", max_len: int = 60) -> str:
    """Greedy translation: the most likely next token, one at a time, until EOS or max_len tokens."""
    model.eval()
    device = next(model.parameters()).device
    lang_token = ID_2UA if direction == "en2ua" else ID_2EN

    # encode adds BOS and EOS, so only the language token goes in front
    input_tensor = torch.LongTensor([lang_token] + encode_one(text)).unsqueeze(0).to(device)
    tgt_indexes = [BOS_IDX]

    for _ in range(max_len):
        tgt_tensor = torch.LongTensor(tgt_indexes).unsqueeze(0).to(device)
        with torch.no_grad():
            pred_token = model(input_tensor, tgt_tensor, PAD_IDX).argmax(2)[:, -1].item()
        tgt_indexes.append(pred_token)
        if pred_token == EOS_IDX:
            break

    return decode_one(tgt_indexes[1:])


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('text', nargs='*', help='sentences to translate')
    a.add_argument('--to', choices=['ua', 'en'], default='ua', help='target language, default ua')
    a.add_argument('--weights', type=Path, default=WEIGHTS, help='transformer_*.pth or checkpoint_*.pth')
    a.add_argument('--max-len', type=int, default=60, help='most tokens in the answer')
    a = a.parse_args()

    if not a.weights.is_file():
        raise SystemExit(
            f"No weights at {a.weights}.\n"
            f"Without trained weights there is no translation. Download transformer_aggressive_ep10.pth (338 MB)\n"
            f"from {DRIVE}\n"
            f"into model_v2/, or pass --weights. To see the code work without them, run: python demo.py")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Transformer(vocab_size=VOCAB, **BASE).to(device)
    state = torch.load(a.weights, map_location=device, weights_only=True)
    model.load_state_dict(state.get('model_state_dict', state))

    direction = 'en2ua' if a.to == 'ua' else 'ua2en'
    texts = a.text or SENTENCES
    width = max(map(len, texts))
    print(f"{a.weights.name}, {device}, {'EN->UA' if a.to == 'ua' else 'UA->EN'}")
    for s in texts:
        print(f"{s:<{width}}  ->  {predict(model, s, direction, a.max_len)}")


if __name__ == '__main__':
    main()
