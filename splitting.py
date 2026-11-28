from .config import *
def grouped_splits(data):
    data=data.reset_index(drop=True)
    outer=StratifiedGroupKFold(n_splits=FOLDS,shuffle=True,random_state=SEED)
    for fold,(dev_i,test_i) in enumerate(outer.split(data,data.y,data.group),1):
        dev=data.iloc[dev_i].reset_index(drop=True); test=data.iloc[test_i].reset_index(drop=True)
        inner=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED+fold)
        tr_i,hold_i=next(inner.split(dev,dev.y,dev.group))
        train=dev.iloc[tr_i].reset_index(drop=True); hold=dev.iloc[hold_i].reset_index(drop=True)
        split=StratifiedGroupKFold(n_splits=2,shuffle=True,random_state=SEED+100+fold)
        va_i,ca_i=next(split.split(hold,hold.y,hold.group))
        val=hold.iloc[va_i].reset_index(drop=True); cal=hold.iloc[ca_i].reset_index(drop=True)
        parts=[train,val,cal,test]
        for i,a in enumerate(parts):
            assert a.y.nunique()==2, 'Both classes required; inspect group balance.'
            for b in parts[i+1:]: assert set(a.group).isdisjoint(b.group)
        yield fold,train,val,cal,test

