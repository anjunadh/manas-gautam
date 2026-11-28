from .config import *
import kagglehub
SLUGS={'radiography':'tawsifurrahman/covid19-radiography-database', 'qu_ex':'anasmohammedtahir/covidqu'}
def norm_name(s): return ''.join(c for c in s.lower() if c.isalnum())
CLASS={'covid':1,'covid19':1,'normal':0}
EXT={'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}
def index_pairs(root, source):
    rows=[]; skipped=0
    for d in sorted(root.rglob('*')):
        if not d.is_dir() or norm_name(d.name)!='images': continue
        relative=d.relative_to(root).parts
        if any('infection' in norm_name(p) and norm_name(p) not in {'noncovid','noncovid19'} for p in relative[:-1]): continue
        y=CLASS.get(norm_name(d.parent.name))
        if y is None: continue
        # Restrict to lung masks; never accept infection masks.
        mask_dirs=[p for p in d.parent.iterdir() if p.is_dir() and norm_name(p.name) in {'masks','lungmasks','lungmask','lungsegmentationmasks'}]
        mask_dirs.sort(key=lambda p: norm_name(p.name)=='masks')
        mask_index={}
        for mdir in mask_dirs:
            for p in sorted(mdir.rglob('*')):
                if p.is_file() and p.suffix.lower() in EXT: mask_index.setdefault(p.stem.lower(),p)
        for p in sorted(d.iterdir()):
            if not p.is_file() or p.suffix.lower() not in EXT: continue
            m=mask_index.get(p.stem.lower())
            if m is None: skipped+=1; continue
            rows.append(dict(image=str(p),mask=str(m),y=y,source=source))
    print(source,'paired:',len(rows),'unpaired:',skipped)
    if not rows: raise RuntimeError(f'No lung-mask pairs found under {root}; inspect dataset layout and adapt index_pairs.')
    return pd.DataFrame(rows)
def collect_data():
    roots={}
    for name in (['radiography','qu_ex'] if RUN_QU_EX or RUN_EXTERNAL else ['radiography']):
        roots[name]=Path(LOCAL_ROOTS[name] or kagglehub.dataset_download(SLUGS[name])).resolve()
        print(name,roots[name])
    
    raw=pd.concat([index_pairs(p,s) for s,p in roots.items()],ignore_index=True)
    print(pd.crosstab(raw.source,raw.y))
    raw.to_csv(ROOT/'raw_manifest.csv',index=False)
    return raw

