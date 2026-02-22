import os
from pathlib import Path

root = Path('slices_256') / 'train'
if not root.exists():
    print('slices_256/train not found')
    raise SystemExit(1)

classes = []
all_subjects = set()
per_class = {}
for cls in sorted(p.name for p in root.iterdir() if p.is_dir()):
    class_dir = root / cls
    subjects = set()
    for fname in class_dir.iterdir():
        if fname.suffix.lower() != '.png':
            continue
        base = fname.name
        # remove .png
        if base.endswith('.png'):
            base = base[:-4]
        parts = base.split('_slice', 1)
        sid = parts[0]
        sid = sid.replace('.nii.gz', '').replace('.nii', '')
        subjects.add(sid)
        all_subjects.add(sid)
    per_class[cls] = subjects

print('Per-class subject counts:')
for cls, sset in per_class.items():
    print(f'  {cls}: {len(sset)}')
print(f'Total unique training subjects: {len(all_subjects)}')
print('\nExample subjects per class (first 10):')
for cls, sset in per_class.items():
    print(f'  {cls}:', sorted(list(sset))[:10])
