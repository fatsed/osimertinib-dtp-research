"""Verify original Actions ZIPs against the tracked provider inventory."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path


def verify(inventory, directory):
    data = json.loads(inventory.read_text(encoding='utf-8'))
    rows = []
    seen = set()
    for run in data['runs']:
        for item in run['artifacts']:
            aid = item['id']
            if aid in seen:
                raise ValueError(f'duplicate artifact {aid}')
            seen.add(aid)
            name = f"{aid}-{item['name']}.zip"
            if Path(name).name != name:
                raise ValueError('invalid archive name')
            path = directory / name
            with path.open('rb') as stream:
                h = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1048576), b''):
                    h.update(chunk)
            digest = h.hexdigest()
            size = path.stat().st_size
            if size != item['size_in_bytes'] or 'sha256:' + digest != item['digest']:
                raise ValueError(f'size or SHA-256 mismatch: {name}')
            with zipfile.ZipFile(path) as z:
                bad = z.testzip()
                if bad is not None:
                    raise ValueError(f'CRC failure: {name}: {bad}')
                rows.append(dict(id=aid, filename=name, size_bytes=size, sha256=digest, crc_pass=True, members=z.namelist()))
    if not rows:
        raise ValueError('empty inventory')
    return dict(status='passed', count=len(rows), total_bytes=sum(r['size_bytes'] for r in rows), artifacts=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inventory', type=Path)
    p.add_argument('directory', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    report = verify(a.inventory, a.directory)
    with a.out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
