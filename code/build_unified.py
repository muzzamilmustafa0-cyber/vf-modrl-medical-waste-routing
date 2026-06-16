import os, csv, shutil, random, hashlib
from collections import Counter, defaultdict
random.seed(42)
RAW = os.path.join(os.path.dirname(__file__), '..', '..', 'datasets_raw')
OUT = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'unified')
RAW = os.path.abspath(RAW)
OUT = os.path.abspath(OUT)
EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
GENERAL_CAP = 2000
MW40 = {'gauze': 'infectious', 'glove_pair_latex': 'infectious', 'glove_pair_nitrile': 'infectious', 'glove_pair_surgery': 'infectious', 'glove_single_latex': 'infectious', 'glove_single_nitrile': 'infectious', 'glove_single_surgery': 'infectious', 'medical_cap': 'general', 'medical_glasses': 'general', 'shoe_cover_pair': 'general', 'shoe_cover_single': 'general', 'test_tube': 'pathological', 'urine_bag': 'pathological'}
PBW = {'(BT) Body Tissue or Organ': 'pathological', '(ME) Metal equipment -packaging': 'general', '(OW) Organic wastes': 'general', '(PP) Paper equipment-packaging': 'general', '(SN) Syringe needles': 'sharps', 'Gauze': 'infectious', 'Gloves': 'infectious', 'Mask': 'infectious', 'Syringe': 'sharps', 'Tweezers': 'sharps'}
GARBAGE = {'cardboard': 'general', 'glass': 'general', 'metal': 'general', 'paper': 'general', 'plastic': 'general', 'trash': 'general', 'biological': 'general'}

def img_files(d):
    return [f for f in os.listdir(d) if f.lower().endswith(EXTS) and os.path.isfile(os.path.join(d, f))]

def collect():
    items = []
    base = os.path.join(RAW, 'Medical Waste 4.0')
    for cls, uni in MW40.items():
        d = os.path.join(base, cls)
        if not os.path.isdir(d):
            print('  [warn] missing', d)
            continue
        for f in os.listdir(d):
            if f.lower().endswith('.jpeg'):
                items.append((os.path.join(d, f), 'mw40', cls, uni))
    base = os.path.join(RAW, 'Kaggle_Dataset1', 'Pharmaceutical and Biomedical Waste (PBW)')
    for cls, uni in PBW.items():
        d = os.path.join(base, cls)
        if not os.path.isdir(d):
            print('  [warn] missing', d)
            continue
        for split in ('Train images', 'Test images'):
            sd = os.path.join(d, split)
            if os.path.isdir(sd):
                for f in img_files(sd):
                    items.append((os.path.join(sd, f), 'pbw', cls, uni))
    base = os.path.join(RAW, 'Garbage_Dataset', 'standardized_256')
    for cls, uni in GARBAGE.items():
        d = os.path.join(base, cls)
        if not os.path.isdir(d):
            print('  [warn] missing', d)
            continue
        for f in img_files(d):
            items.append((os.path.join(d, f), 'garbage', cls, uni))
    return items

def main():
    items = collect()
    print('collected raw items:', len(items))
    general = [it for it in items if it[3] == 'general']
    others = [it for it in items if it[3] != 'general']
    if len(general) > GENERAL_CAP:
        random.shuffle(general)
        general = general[:GENERAL_CAP]
    items = others + general
    if os.path.isdir(OUT):
        for c in os.listdir(OUT):
            p = os.path.join(OUT, c)
            if os.path.isdir(p):
                shutil.rmtree(p)
    os.makedirs(OUT, exist_ok=True)
    for uni in ('sharps', 'infectious', 'pathological', 'general'):
        os.makedirs(os.path.join(OUT, uni), exist_ok=True)
    manifest = []
    counters = defaultdict(int)
    seen_hash = set()
    dups = 0
    by_class = Counter()
    by_src_class = Counter()
    for src_path, source, orig, uni in items:
        try:
            with open(src_path, 'rb') as fh:
                h = hashlib.md5(fh.read(65536)).hexdigest()
        except Exception as e:
            print('  [skip]', src_path, e)
            continue
        if h in seen_hash:
            dups += 1
            continue
        seen_hash.add(h)
        counters[source, orig] += 1
        safe_orig = orig.replace(' ', '_').replace('(', '').replace(')', '')
        ext = os.path.splitext(src_path)[1].lower()
        if ext == '.jpeg':
            ext = '.jpg'
        name = f'{source}__{safe_orig}__{counters[source, orig]:04d}{ext}'
        dst = os.path.join(OUT, uni, name)
        shutil.copy2(src_path, dst)
        manifest.append((os.path.join(uni, name), source, orig, uni))
        by_class[uni] += 1
        by_src_class[source, uni] += 1
    with open(os.path.join(OUT, 'manifest.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['path', 'source', 'orig_label', 'unified_class'])
        w.writerows(manifest)
    lines = []
    lines.append(f'Unified images: {len(manifest)}   (deduped {dups})')
    lines.append('')
    lines.append('Per unified class:')
    for c in ('sharps', 'infectious', 'pathological', 'general'):
        lines.append(f'  {c:14} {by_class[c]:>6}')
    lines.append('')
    lines.append('Per source x class:')
    for s, c in sorted(by_src_class):
        lines.append(f'  {s:8} {c:14} {by_src_class[s, c]:>6}')
    summary = '\n'.join(lines)
    with open(os.path.join(OUT, 'summary.txt'), 'w', encoding='utf-8') as f:
        f.write(summary + '\n')
    print(summary)
if __name__ == '__main__':
    main()
