from pathlib import Path
import hashlib, pickle, pickletools, urllib.request, shutil
ROOT=Path(__file__).resolve().parents[1]
VENDOR=ROOT/'vendor/ncm'
SOURCES={'artifacts':'hazyresearch/ncm-checkpoints/resolve/171e156fdf51d73e5013087e8eb45eb68c31fd39',
         'data':'datasets/hazyresearch/ncm-datasets/resolve/6580ba41a4b0a976dde876fbe84d25327617b0e6'}
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def ensure(fetch=False,group=None):
    for line in (ROOT/'checksums.txt').read_text().splitlines():
        sha,name=line.split()
        kind,rel=name.split('/',1)
        if group and group!=kind: continue
        path=ROOT/name
        if path.is_file():
            if digest(path)!=sha: raise ValueError(f'Checksum mismatch at {path}. Move it aside and fetch again.')
            continue
        if not fetch: raise FileNotFoundError(f'Missing {name}. Run python -m lab fetch')
        print('Fetching',name,flush=True)
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(path.suffix+'.part')
        with urllib.request.urlopen(f'https://huggingface.co/{SOURCES[kind]}/{rel}',timeout=180) as src,tmp.open('wb') as dst:
            shutil.copyfileobj(src,dst)
        if digest(tmp)!=sha: raise ValueError(f'Digest mismatch for {name}')
        tmp.replace(path)
def dataset():
    ensure(group='data')
    def read(name):
        b=(ROOT/'data/sudoku/hard'/f'{name}.pickle').read_bytes()
        if any(op.name not in {'MEMOIZE','MARK','APPENDS','FRAME','EMPTY_LIST','PROTO','STOP','BININT1'} for op,_,_ in pickletools.genops(b)):
            raise ValueError('Unexpected dataset encoding')
        return pickle.loads(b)
    return read('puzzles'),read('solutions')
