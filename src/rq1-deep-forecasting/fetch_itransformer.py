
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent


def fetch(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'rq1-research-local-reproduction'})
    with urllib.request.urlopen(request, timeout=45) as response:
        return response.read()


def main():
    root = HERE / 'upstream'
    target = root / 'iTransformer'
    record_path = root / 'itransformer_source.json'
    if target.exists():
        raise FileExistsError('Refusing to replace author code; inspect upstream/itransformer_source.json')
    commit = json.loads(fetch('https://api.github.com/repos/thuml/iTransformer/commits/main'))
    revision = commit['sha']
    url = f'https://codeload.github.com/thuml/iTransformer/zip/{revision}'
    content = fetch(url)
    root.mkdir(exist_ok=True)
    archive = root / f'iTransformer_{revision}.zip'
    archive.write_bytes(content)
    target.mkdir()
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        prefix = f'iTransformer-{revision}/'
        for member in bundle.infolist():
            assert member.filename.startswith(prefix)
            relative = member.filename[len(prefix):]
            if not relative:
                continue
            destination = (target / relative).resolve()
            assert destination.is_relative_to(target.resolve()), 'Unsafe archive member'
            if member.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(bundle.read(member))
    files = [dict(path=p.relative_to(target).as_posix(), bytes=p.stat().st_size,
                  sha256=hashlib.sha256(p.read_bytes()).hexdigest())
             for p in sorted(target.rglob('*')) if p.is_file()]
    record = dict(repository='https://github.com/thuml/iTransformer', commit=revision,
                  commit_date=commit['commit']['committer']['date'],
                  retrieved_at_utc=datetime.now(timezone.utc).isoformat(),
                  archive_url=url, archive_sha256=hashlib.sha256(content).hexdigest(),
                  archive_file=archive.name, author_files_modified=False,
                  license_files=[r['path'] for r in files if 'license' in r['path'].lower()],
                  files=files)
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in record.items() if k != 'files'}, indent=2))
    print('Author files preserved:', len(files))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
