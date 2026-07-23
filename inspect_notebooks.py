import json
import os
for path in ['notebook/pdf_loader.ipynb','notebook/document.ipynb']:
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for i, cell in enumerate(data.get('cells', [])):
            src = ''.join(cell.get('source', []))
            if 'gsk_' in src or 'GROQ_API_KEY' in src:
                print(path, 'cell', i)
                print(src)
                print('---')
