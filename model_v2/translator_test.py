import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


###############################################
# 1) Архітектура трансформера (як у ноутбуці)
###############################################


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.q = nn.Parameter(torch.randn(num_heads, d_model, self.d_head))
        self.k = nn.Parameter(torch.randn(num_heads, d_model, self.d_head))
        self.v = nn.Parameter(torch.randn(num_heads, d_model, self.d_head))

        self.dropout = nn.Dropout(dropout)

    def forward(self, X, kv_input=None, mask=None, apply_causal_masking=True):
        B, T, d = X.shape
        H = self.num_heads
        d_h = self.d_head

        kv_source = kv_input if kv_input is not None else X

        Q = torch.einsum('btd,hdf->bhtf', X, self.q)
        K = torch.einsum('btd,hdf->bhtf', kv_source, self.k)
        V = torch.einsum('btd,hdf->bhtf', kv_source, self.v)

        scores = torch.einsum("bhtf,bhsf->bhts", Q, K) / (d_h ** 0.5)

        if mask is not None:
            scores = scores.masked_fill(mask, float('-inf'))

        if apply_causal_masking:
            causal_mask = torch.triu(torch.ones(T, T, device=X.device), diagonal=1).bool()
            scores = scores.masked_fill(causal_mask, float('-inf'))

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.einsum("bhts,bhsf->bhtf", attn, V)
        out = out.permute(0, 2, 1, 3).reshape(B, T, d)

        return out


class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(d_model))

    def forward(self, X):
        rms_norm = torch.sqrt(torch.sum((X ** 2), dim=-1, keepdim=True) / self.d_model + self.eps)
        y = self.gamma * X / rms_norm
        return y


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, dim_ff, dropout=0.1, eps=1e-6):
        super().__init__()
        self.mhsa = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = RMSNorm(d_model, eps)
        self.norm2 = RMSNorm(d_model, eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, X, mask=None):
        X = X + self.dropout1(self.mhsa(self.norm1(X), apply_causal_masking=False, mask=mask))
        X = X + self.dropout2(self.ff(self.norm2(X)))
        return X


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, dim_ff, dropout=0.1, eps=1e-6):
        super().__init__()
        self.masked_mhsa = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.cross_mhsa = MultiHeadSelfAttention(d_model, num_heads, dropout)

        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )

        self.norm1 = RMSNorm(d_model, eps)
        self.norm2 = RMSNorm(d_model, eps)
        self.norm3 = RMSNorm(d_model, eps)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, X, enc_output, src_mask=None, tgt_mask=None):
        X = X + self.dropout1(self.masked_mhsa(self.norm1(X), apply_causal_masking=True, mask=tgt_mask))
        X = X + self.dropout2(self.cross_mhsa(self.norm2(X), kv_input=enc_output, apply_causal_masking=False, mask=src_mask))
        X = X + self.dropout3(self.ff(self.norm3(X)))
        return X


class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, dim_ff, num_layers=6, max_len=512, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.max_len = max_len

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_indices = torch.arange(0, d_model).float().unsqueeze(0)
        div = 10000 ** (div_indices / d_model)
        pe[0::2] = torch.sin(position / div)[::2]
        pe[1::2] = torch.cos(position / div)[1::2]
        self.register_buffer('positional_encoding', pe.unsqueeze(0))

        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, dim_ff)
            for _ in range(num_layers)
        ])

        self.norm = RMSNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, X, mask=None):
        seq_len = X.size(1)
        X = self.embedding(X) + self.positional_encoding[:, :seq_len, :]
        X = self.dropout(X)

        for layer in self.layers:
            X = layer(X, mask=mask)

        return self.norm(X)


class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, dim_ff, num_layers=6, max_len=512, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.embedding = nn.Embedding(vocab_size, d_model)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_indices = torch.arange(0, d_model).float().unsqueeze(0)
        div = 10000 ** (div_indices / d_model)
        pe[0::2] = torch.sin(position / div)[::2]
        pe[1::2] = torch.cos(position / div)[1::2]
        self.register_buffer('positional_encoding', pe.unsqueeze(0))

        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, dim_ff)
            for _ in range(num_layers)
        ])

        self.norm = RMSNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, X, enc_output, src_mask=None, tgt_mask=None):
        seq_len = X.size(1)
        X = self.embedding(X) + self.positional_encoding[:, :seq_len, :]
        X = self.dropout(X)

        for layer in self.layers:
            X = layer(X, enc_output, src_mask=src_mask, tgt_mask=tgt_mask)

        return self.norm(X)


class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, dim_ff, num_layers=6, max_len=512, dropout=0.1):
        super().__init__()
        self.encoder = TransformerEncoder(vocab_size, d_model, num_heads, dim_ff, num_layers, max_len, dropout)
        self.decoder = TransformerDecoder(vocab_size, d_model, num_heads, dim_ff, num_layers, max_len, dropout)
        self.output_layer = nn.Linear(d_model, vocab_size)

    def forward(self, input_seq, target_seq, pad_token_idx):
        input_mask = (input_seq == pad_token_idx)[:, None, None, :]
        target_mask = (target_seq == pad_token_idx)[:, None, None, :]
        enc_output = self.encoder(input_seq, input_mask)
        dec_output = self.decoder(target_seq, enc_output, src_mask=input_mask, tgt_mask=target_mask)
        logits = self.output_layer(dec_output)
        return logits


###############################################
# 2) BPE токенізатор (як у ноутбуці)
###############################################


def byte_encode(lines):
    return [list(line.encode('utf-8')) for line in lines]


def encode_eos(lines):
    return [[256] + line + [257] for line in lines]  # 256: BOS, 257: EOS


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


###############################################
# 3) Завантаження словника та моделі
###############################################


def read_mapping_dict_from_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return {int(k): v for k, v in data.items()}


BASE_DIR = Path(__file__).resolve().parent

mapping_path = BASE_DIR / "mapping_29218.json"
if not mapping_path.exists():
    raise FileNotFoundError(f"Не знайдено mapping_29218.json за шляхом: {mapping_path}")

mapping_dict = read_mapping_dict_from_json(mapping_path)

base_vocab_size = max(mapping_dict.keys()) + 1
ID_2UA = base_vocab_size + 0
ID_2EN = base_vocab_size + 1
PAD_IDX = base_vocab_size + 2
vocab_size_real = base_vocab_size + 3

BOS_IDX = 256
EOS_IDX = 257

print(f"⚙️ Словник завантажено. Base vocab = {base_vocab_size}")
print(f"   ID_2UA={ID_2UA}, ID_2EN={ID_2EN}, PAD_IDX={PAD_IDX}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🖥️  Device: {device}")

d_model = 512
dim_ff = 2048
num_heads = 8
num_layers = 6
dropout = 0.1
PADDED_LEN = 128

model = Transformer(
    vocab_size=vocab_size_real,
    d_model=d_model,
    num_heads=num_heads,
    dim_ff=dim_ff,
    num_layers=num_layers,
    max_len=PADDED_LEN,
    dropout=dropout,
).to(device)

checkpoint_path = BASE_DIR / "checkpoint_aggressive_ep10.pth"
weights_path = BASE_DIR / "transformer_aggressive_ep10.pth"

if checkpoint_path.exists():
    print(f"🔄 Завантажую чекпоінт: {checkpoint_path.name}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
elif weights_path.exists():
    print(f"🔄 Завантажую ваги моделі: {weights_path.name}")
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
else:
    print("⚠️ Увага: чекпоінти не знайдено, модель з випадковими вагами.")

model.eval()


###############################################
# 4) Функція перекладу
###############################################


def predict(text: str, direction: str = "en2ua", max_len: int = 60) -> str:
    """Простий greedy-переклад для EN↔UA."""

    model.eval()
    device_ = next(model.parameters()).device

    # Визначаємо напрямок
    if direction == "en2ua":
        lang_token = ID_2UA
    else:
        lang_token = ID_2EN

    # Кодуємо текст
    encoded_ids = encode([text], mapping_dict, base_vocab_size)[0]

    # Формуємо вхід: [LANG_TOKEN, BOS, ... ids ..., EOS]
    # encode вже додає BOS/EOS, тому додаємо тільки LANG_TOKEN спереду
    input_ids = [lang_token] + encoded_ids
    input_tensor = torch.LongTensor(input_ids).unsqueeze(0).to(device_)

    # Генерація (greedy)
    tgt_indexes = [BOS_IDX]

    for _ in range(max_len):
        tgt_tensor = torch.LongTensor(tgt_indexes).unsqueeze(0).to(device_)

        with torch.no_grad():
            output = model(input_tensor, tgt_tensor, PAD_IDX)
            pred_token = output.argmax(2)[:, -1].item()

        tgt_indexes.append(pred_token)

        if pred_token == EOS_IDX:
            break

    # Декодуємо
    result_ids = tgt_indexes[1:]  # Відрізаємо перший BOS
    clean_ids = [x for x in result_ids if x not in [PAD_IDX, BOS_IDX, EOS_IDX]]
    translated_text = decode([clean_ids], mapping_dict, base_vocab_size)[0]

    return translated_text


###############################################
# 5) Простий тестовий прогін
###############################################


if __name__ == "__main__":
    print("\n🤖 ТЕСТУВАННЯ (ЕПОХА 10, EN→UA):")

    sentences = [
        # --- 1. Базові фрази ---
        "How are you?",           # Як справи? / Як ви?
        "Thank you very much.",   # Дуже дякую.
        "I do not know.",         # Я не знаю.
        "What is this?",          # Що це?
        "See you later.",         # Побачимось пізніше.

        # --- 2. Прості ствердження ---
        "This is a book.",        # Це книга.
        "He is a good man.",      # Він хороша людина.
        "I have a problem.",      # У мене є проблема.
        "We need help.",          # Нам потрібна допомога.
        "It is very important.",  # Це дуже важливо.

        # --- 3. Час і місце ---
        "Where are you?",         # Де ти? / Де ви?
        "I am at home.",          # Я вдома.
        "What time is it?",       # Котра година?
        "I want to sleep.",       # Я хочу спати.

        # --- 4. Прості заперечення ---
        "No problem.",            # Без проблем.
        "I cannot do this.",      # Я не можу це зробити.
        "This is not true.",      # Це неправда.
    ]

    print("\n🤖 ТЕСТУВАННЯ ЛЕГКИХ ФРАЗ:")
    for s in sentences:
        try:
            res = predict(s, direction="en2ua")
            print(f"🇬🇧 {s:<25} -> 🇺🇦 {res}")
        except Exception as e:
            print(f"❌ {s}: {e}")
