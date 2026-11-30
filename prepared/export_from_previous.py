"""Повторно сохранить результаты подготовки из второго блокнота."""
import json
from pathlib import Path
root = Path(__file__).resolve().parents[1]
import os
os.chdir(root)
notebook = json.loads((root / '02_Kickstarter_Preprocessing.ipynb').read_text())
namespace = {}
for cell in notebook['cells']:
    source = ''.join(cell['source'])
    if cell['cell_type'] != 'code':
        continue
    if source.startswith('# Единственный fit'):
        break
    # Сравнение масштабов и графики не нужны для сохранения признаков.
    if source.startswith(('goal_train =', 'scale_rows =', 'fig, axes =', 'before = scale_summary')):
        continue
    exec(source, namespace)
for split in ['train', 'test']:
    data = namespace['X_' + split].copy()
    data['target'] = namespace['y_' + split]
    data.to_csv(root / 'prepared' / (split + '.csv.gz'), index_label='row_id',
                compression={'method': 'gzip', 'mtime': 0})
print('Подготовленные train/test сохранены')
