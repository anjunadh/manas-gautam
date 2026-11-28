from .config import *
def decode(u,joint=False):
    u=np.clip(u,0,1)
    h=dict(lr=float(10**(-5+u[0]*(np.log10(2e-3)+5))),dropout=float(.2+.4*u[1]),
           batch=[16,32,64][min(2,int(u[2]*3))],l2=float(10**(-6+3*u[3])),fusion=[128,256,512,1024][min(3,int(u[4]*4))],seg_lr=1e-3,threshold=.5)
    if joint: h.update(threshold=float(.3+.4*u[5]),seg_lr=float(10**(-5+2*u[6])))
    return h

def dominates(a,b): return bool(np.all(a<=b) and np.any(a<b))
def ranks_crowding(items):
    f=np.array([v['f'] for v in items]); remaining=list(range(len(items))); rank=np.zeros(len(items),int); crowd=np.zeros(len(items)); r=0
    while remaining:
        front=[i for i in remaining if not any(dominates(f[j],f[i]) for j in remaining if j!=i)]
        for i in front: rank[i]=r
        for k in range(f.shape[1]):
            order=sorted(front,key=lambda i:f[i,k]); crowd[order[0]]=crowd[order[-1]]=np.inf
            span=f[order[-1],k]-f[order[0],k]
            if span>0:
                for j in range(1,len(order)-1): crowd[order[j]]+=(f[order[j+1],k]-f[order[j-1],k])/span
        remaining=[i for i in remaining if i not in front]; r+=1
    return rank,crowd

def mocro(evaluate,budget=TRIALS,joint=False,seed=SEED,random_only=False):
    rng=np.random.default_rng(seed); reef=[None]*20; archive=[]; dim=7 if joint else 5
    def trial(u):
        h=decode(u,joint); f=np.asarray(evaluate(h,len(archive)+1),float)
        if not np.isfinite(f).all(): raise RuntimeError('Nonfinite trial objective')
        item=dict(u=np.array(u),h=h,f=f); archive.append(item); return item
    def settle(item):
        for pos in rng.choice(20,3,replace=False):
            old=reef[pos]
            if old is None or dominates(item['f'],old['f']): reef[pos]=item; return
            if not dominates(old['f'],item['f']):
                pop=[x for x in reef if x is not None]+[item]; ranks,crowd=ranks_crowding(pop); j=next(i for i,x in enumerate(pop) if x is old)
                if (ranks[-1],-crowd[-1])<(ranks[j],-crowd[j]): reef[pos]=item; return
    for pos in rng.choice(20,min(12,budget),replace=False): reef[pos]=trial(rng.random(dim))
    stagnation=0; previous=None
    while len(archive)<budget:
        pop=[x for x in reef if x is not None]; order=rng.permutation(len(pop)); larvae=[]
        for j in range(0,int(.8*len(pop))//2*2,2):
            alpha=rng.random(); larvae.append(alpha*pop[order[j]]['u']+(1-alpha)*pop[order[j+1]]['u'])
        for j in order[int(.8*len(pop))//2*2:]: larvae.append(np.clip(pop[j]['u']+rng.normal(0,.15,dim),0,1))
        ranks,crowd=ranks_crowding(pop); best=sorted(range(len(pop)),key=lambda i:(ranks[i],-crowd[i]))
        for j in best[:max(1,int(.1*len(pop)))]: larvae.append(np.clip(pop[j]['u']+rng.normal(0,.075,dim),0,1))
        if random_only: larvae=[rng.random(dim) for _ in larvae]
        for u in larvae:
            if len(archive)>=budget: break
            settle(trial(u))
        if rng.random()<.2 and len(pop)>2:
            slots=[i for i,x in enumerate(reef) if x is not None]; live=[reef[i] for i in slots]; rr,cc=ranks_crowding(live)
            for j in sorted(range(len(live)),key=lambda i:(rr[i],-cc[i]),reverse=True)[:max(1,int(.1*len(live)))]: reef[slots[j]]=None
        ideal=np.min([x['f'] for x in archive],axis=0)
        stagnation=stagnation+1 if previous is not None and np.allclose(ideal,previous) else 0; previous=ideal
        if stagnation>=3:
            for pos in rng.choice(20,6,replace=False):
                if len(archive)>=budget: break
                reef[pos]=trial(rng.random(dim))
            stagnation=0
    f=np.array([x['f'] for x in archive]); ranks,_=ranks_crowding(archive); normalized=(f-f.min(0))/np.maximum(f.max(0)-f.min(0),1e-12)
    front=np.flatnonzero(ranks==0); chosen=front[np.argmin(np.linalg.norm(normalized[front],axis=1))]
    log=pd.DataFrame([{**x['h'],**{f'objective_{j}':v for j,v in enumerate(x['f'])},'pareto':ranks[i]==0,'selected':i==chosen} for i,x in enumerate(archive)])
    return archive[chosen]['h'],log
