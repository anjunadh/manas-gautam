from .config import *
def audit(df):
    good=[]; bad=[]
    for r in df.to_dict('records'):
        try:
            with Image.open(r['image']) as im:
                im=im.convert('L'); a=np.asarray(im)
                if min(a.shape)<16 or a.std()==0: raise ValueError('invalid image')
                sha=hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()
                ph=int(str(imagehash.phash(im)),16)
            with Image.open(r['mask']) as mm:
                m=np.asarray(mm.convert('L'))
                if min(m.shape)<16 or not np.any(m) or np.all(m>0): raise ValueError('invalid lung mask')
            good.append({**r,'sha':sha,'phash':format(ph,'016x')})
        except Exception as e: bad.append({**r,'reason':str(e)})
    pd.DataFrame(bad).to_csv(ROOT/'rejected.csv',index=False)
    out=pd.DataFrame(good).reset_index(drop=True)
    if out.empty: raise RuntimeError('No valid pairs')
    return out

def preprocess(raw):
    df=audit(raw)
    parent=list(range(len(df)))
    def find(i):
        while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
        return i
    def union(i,j):
        a,b=find(i),find(j)
        if a!=b: parent[b]=a
    buckets=defaultdict(list); hashes=[int(h,16) for h in df.phash]
    for i,h in enumerate(hashes):
        candidates=set()
        for band,(offset,width) in enumerate([(0,13),(13,13),(26,13),(39,13),(52,12)]):
            key=(band,(h>>offset)&((1<<width)-1)); candidates.update(buckets[key]); buckets[key].append(i)
        for j in candidates:
            if (h^hashes[j]).bit_count()<=4: union(i,j)
    for _,inds in df.groupby('sha').groups.items():
        for i in inds: union(inds[0],i)
    df['dup_group']=[find(i) for i in range(len(df))]
    conflicts=set(df.groupby('dup_group').y.nunique().loc[lambda x:x>1].index)
    if PATIENT_MANIFEST:
        meta=pd.read_csv(PATIENT_MANIFEST,dtype=str).drop_duplicates('image').set_index('image')
        for col in ['patient_id','source_group']:
            if col not in meta: continue
            values=df.image.map(meta[col]); print(col,'coverage',values.notna().mean())
            for _,inds in values.dropna().groupby(values.dropna()).groups.items():
                for i in inds: union(inds[0],i)
    else: warnings.warn('No verified patient/source IDs: duplicate-grouped image evaluation only.')
    df['group']=[find(i) for i in range(len(df))]
    df=df[~df.dup_group.isin(conflicts)].copy()
    # Exclude cross-source groups from the secondary evaluation, keeping primary first.
    primary_groups=set(df.loc[df.source=='radiography','group'])
    df=df[~((df.source=='qu_ex') & df.group.isin(primary_groups))]
    df=df.sort_values(['source','image']).drop_duplicates('sha').reset_index(drop=True)
    if QUICK_RUN:
        df=df.groupby(['source','y'],group_keys=False).sample(n=min(100,int(df.groupby(['source','y']).size().min())),random_state=SEED).reset_index(drop=True)
    df.to_csv(ROOT/'clean_manifest.csv',index=False)
    print(pd.crosstab(df.source,df.y), 'conflicting duplicate groups removed:',len(conflicts))
    return df

