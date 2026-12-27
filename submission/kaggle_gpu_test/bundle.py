"""Refresh the private runner's embedded sources without uploading anything."""
import base64
import gzip
import io
import json
from pathlib import Path
import textwrap
import zipfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILES = (
    'evaluate.py', 'gdnbench/__init__.py', 'gdnbench/backbone.py', 'gdnbench/config.py',
    'gdnbench/cuda.py', 'gdnbench/e2e_bench.py', 'gdnbench/kernel_bench.py', 'gdnbench/model.py',
    'gdnbench/reference.py', 'gdnbench/settings.py', 'gdnbench/slots.py', 'gdnbench/timing.py',
    'gdnbench/weights.py', 'submission/solution.py', 'submission/test_solution.py',
    'submission/rigorous_test.py', 'data/dev_test_set.json', 'data/eval_tokens.json', 'data/eval_text.txt',
)


def main():
    metadata = json.loads((HERE / 'kernel-metadata.json').read_text())
    if metadata.get('is_private') is not True:
        raise ValueError('The Kaggle kernel must be private.')
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, 'w') as output:
        for name in FILES:
            output.writestr(zipfile.ZipInfo(name), (ROOT / name).read_bytes())
    encoded = base64.b64encode(gzip.compress(archive.getvalue(), mtime=0)).decode('ascii')
    runner = HERE / 'gdn_gpu_test.py'
    source = runner.read_text()
    start = source.index('BUNDLE = (')
    end = source.index('root = Path(', start)
    data = ''.join(f'    {line!r}\n' for line in textwrap.wrap(encoded, 100))
    refreshed = source[:start] + 'BUNDLE = (\n' + data + ')\n' + source[end:]
    compile(refreshed, runner.name, 'exec')
    runner.write_text(refreshed)


if __name__ == '__main__':
    main()
