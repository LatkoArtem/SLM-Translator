"""Byte-level BPE from the notebook, cells In [9] to In [18] and In [20], without changes.

model_v2/mapping_29218.json is the whole tokenizer: id -> the pair of ids it merges.
Ids 0-255 are bytes, 256 is BOS, 257 is EOS, 258-29218 are 28,961 merges.

replace_pair has a mistake that is kept, because the weights were trained with it: it misses a pair (a, b)
right after another a. From a a b it makes a a b, not a [ab].
"""
import json
from pathlib import Path
from typing import Union


def byte_encode(lines):
    return [list(line.encode('utf-8')) for line in lines]


def encode_eos(lines):
    return [[256] + line + [257] for line in lines] # 256: BOS, 257: EOS


def replace_pair(lst, pair, new=2000):
    a, b = pair
    it = iter(lst)
    out = []

    for x in it:
        if x == a:
            y = next(it, None)
            if y == b:
                out.append(new)
            else:
                out.append(x)
                if y is not None:
                    out.append(y)
        else:
            out.append(x)

    return out


def bpe_encode(lines: list, mapping_dict: dict, vocab_size: int = None):
    max_vocab_size = max(mapping_dict.keys()) + 1
    if vocab_size is None:
        vocab_size = max_vocab_size

    seos_lines = lines.copy()
    sorted_keys = sorted(mapping_dict.keys())

    for byte_value in sorted_keys:
        if byte_value >= vocab_size:
            break

        new_seos_lines = []
        pair_to_replace = mapping_dict[byte_value]
        for line in seos_lines:
            new_line = replace_pair(line, pair_to_replace, byte_value)
            new_seos_lines.append(new_line)
        seos_lines = new_seos_lines

    return seos_lines


def encode(lines: list, mapping_dict: dict, vocab_size: int = None):
    out = byte_encode(lines)
    out = encode_eos(out)
    bpe_lines = bpe_encode(out, mapping_dict, vocab_size)

    return bpe_lines


def unmerge_byte_pair(lines, value, pair):
    result = []
    [result.extend(pair) if x == value else result.append(x) for x in lines]
    return result


def bpe_decode(lines: list, mapping_dict: dict, vocabulary_size: int = None):
    max_vocab_size = max(mapping_dict.keys()) + 1
    assert vocabulary_size is None or vocabulary_size <= max_vocab_size, f"Vocab size should be <= {max_vocab_size}."
    if vocabulary_size is None:
        vocabulary_size = max_vocab_size
    res_lines = lines.copy()
    for byte_value in range(vocabulary_size - 1, 257, -1):
        pair = mapping_dict[byte_value]
        unmerged_lines = []
        for item in res_lines:
            unmerged_lines.append(unmerge_byte_pair(item, byte_value, pair))
        res_lines = unmerged_lines

    return res_lines


def postprocess_decode(lines):
    out = []
    for line in lines:
        content = line
        valid_bytes = bytes([b for b in content if isinstance(b, int) and 0 <= b <= 255])
        text = valid_bytes.decode("utf-8", errors="replace")
        out.append(text)

    return out


def decode(lines, mapping_dict, vocab_size):
    out = bpe_decode(lines, mapping_dict, vocab_size)
    out = postprocess_decode(out)

    return out


def read_mapping_dict_from_json(filename: Union[str, Path]) -> dict:
    with open(filename, "r", encoding="utf-8") as f:
        data = json.load(f)

    mapping_dict = {int(k): v for k, v in data.items()}

    return mapping_dict


MAPPING_FILE = Path(__file__).resolve().parent.parent / 'model_v2' / 'mapping_29218.json'
MAPPING = read_mapping_dict_from_json(MAPPING_FILE)
BASE_VOCAB = max(MAPPING) + 1  # 29,219, printed in cell In [24]
ID_2UA, ID_2EN, PAD_IDX = BASE_VOCAB, BASE_VOCAB + 1, BASE_VOCAB + 2
VOCAB = BASE_VOCAB + 3  # 29,222: the size of the embeddings and of the output layer
BOS_IDX, EOS_IDX = 256, 257


def encode_one(text):
    return encode([text], MAPPING, BASE_VOCAB)[0]


def decode_one(ids):
    return decode([[i for i in ids if i not in (PAD_IDX, BOS_IDX, EOS_IDX)]], MAPPING, BASE_VOCAB)[0]
