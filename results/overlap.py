"""Counts pairs of the start of train.txt that also occur in val.txt.

train.txt (6.1 GB) is read from standard input, so a part of it can be checked without saving it:

    curl -sL -r 0-2147483647 "<download link of train.txt>" | python results/overlap.py model_v2/val.txt
"""
import sys, hashlib
val = [l.strip().split('\t') for l in open(sys.argv[1], encoding='utf-8') if l.strip()]
val = [tuple(p) for p in val if len(p) == 2]
h = lambda p: hashlib.blake2b('\t'.join(p).encode(), digest_size=12).digest()
vset = {h(p): i for i, p in enumerate(val)}
he = lambda en: hashlib.blake2b(en.encode(), digest_size=12).digest()
scored = [he(p[0]) for p in val[:3200]]
ven, en_found = set(scored), set()
n = bad = hit = en3200 = 0
seen = set()
for raw in sys.stdin.buffer:
    line = raw.decode('utf-8', 'replace').strip()
    if not line: continue
    parts = line.split('\t')
    if len(parts) != 2: bad += 1; continue
    n += 1
    k = h(parts)
    if k in vset:
        hit += 1; seen.add(vset[k])
    e = he(parts[0])
    if e in ven: en3200 += 1; en_found.add(e)
print(f'train pairs read: {n:,} (last line may be cut), malformed lines: {bad:,}')
print(f'train pairs that also occur in val.txt: {hit:,}; distinct val pairs found: {len(seen):,} of {len(val):,}')
print(f'of the first 3,200 val pairs (the ones scored): {len({i for i in seen if i < 3200})} found as whole pairs; '
      f'{sum(e in en_found for e in scored)} have their English side in {en3200:,} of these train lines')
