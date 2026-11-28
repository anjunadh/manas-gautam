from .config import *
from .splitting import *
from .segmentation import *
from .classifier import *
from .metrics import *
from .mocro import *
import shutil

def make_roi_parts(seg,parts,stats,threshold,folder):
    return [cache_roi(seg,p,stats,threshold,folder/name) for p,name in zip(parts,['train','val','cal','test'])]

def run_fold(source,fold,train,val,cal,test,joint=False,method='mocro',backbones=('vgg16','resnet50'),roi=True):
    folder=ROOT/source/f'{method}_joint{int(joint)}_roi{int(roi)}_{"_".join(backbones)}'/f'fold_{fold}'
    folder.mkdir(parents=True,exist_ok=True)
    for name,p in zip(['train','val','cal','test'],[train,val,cal,test]): p.to_csv(folder/f'{name}.csv',index=False)
    keras.backend.clear_session(); keras.utils.set_random_seed(SEED+fold)
    stats=fold_stats(train)
    architecture=get_model_module(backbones,method)
    seg,seg_history=fit_unet(train,val,stats,builder=architecture.build_unet)
    seg.save_weights(folder/'default_unet.weights.h5')
    fixed=[cache_roi(seg,p,stats,.5,folder/'roi_fixed'/name) for p,name in zip([train,val],['train','val'])] if roi else [train,val]
    # Reference complexity measured under the same hardware and input conditions.
    ref,_=build_classifier(DEFAULT,backbones,method); pref=ref.count_params(); lref=latency_ms(ref)
    if joint: pref+=seg.count_params(); lref+=latency_ms(seg,1)
    del ref, _; gc.collect()
    def evaluate(h,trial):
        # No validation/test calibration data used in candidate fitness.
        keras.backend.clear_session(); keras.utils.set_random_seed(SEED+fold)
        candidate_seg=None; temporary=folder/'candidate_roi'
        if joint:
            candidate_seg,_=fit_unet(train,val,stats,h['seg_lr'],CAND_EPOCHS,builder=architecture.build_unet)
            a,b=[cache_roi(candidate_seg,p,stats,h['threshold'],temporary/name) for p,name in zip([train,val],['train','val'])]
        else: a,b=fixed
        model,cam,_=fit_classifier(a,b,h,CAND_EPOCHS,backbones,roi,method)
        p=softmax(logits_for(model,b,h['batch'],roi),axis=1)[:,1]
        f=[1-roc_auc_score(b.y,p),ece(b.y,p)]; params=model.count_params(); lat=latency_ms(model)
        if joint:
            dice=seg_metrics(candidate_seg,val,stats,h['threshold']).dice.mean(); f.append(1-dice)
            params+=candidate_seg.count_params(); lat+=latency_ms(candidate_seg,1)
        f.append(.5*params/pref+.5*min(lat/lref,1.5))
        print('Trial',trial,h,'objectives:',f)
        del model,cam,candidate_seg; gc.collect()
        if temporary.exists(): shutil.rmtree(temporary)
        return f
    if method=='default': h=DEFAULT.copy(); search=pd.DataFrame()
    else: h,search=mocro(evaluate,joint=joint,seed=SEED+fold,random_only=(method=='random'))
    search.to_csv(folder/'optimizer_trials.csv',index=False)
    # Rebuild selected segmentation with full training budget if jointly optimized.
    del seg; keras.backend.clear_session(); keras.utils.set_random_seed(SEED+fold)
    if joint: seg,seg_history=fit_unet(train,val,stats,h['seg_lr'],builder=architecture.build_unet)
    else:
        seg=architecture.build_unet(); seg.load_weights(folder/'default_unet.weights.h5')
    seg.save_weights(folder/'unet.weights.h5')
    a,b,c,d=make_roi_parts(seg,[train,val,cal,test],stats,h['threshold'],folder/'roi_final') if roi else [train,val,cal,test]
    model,cam,history=fit_classifier(a,b,h,FINAL_EPOCHS,backbones,roi,method)
    # Independent internal calibration; outer test fold still unused for selection.
    temp=temperature(logits_for(model,c,h['batch'],roi),c.y.to_numpy())
    z=logits_for(model,d,h['batch'],roi); p0=softmax(z,axis=1)[:,1]; p=softmax(z/temp,axis=1)[:,1]
    out=d[['image','mask','y','group','source']].copy(); out['fold']=fold; out['p_raw']=p0; out['p']=p; out['pred']=(p>=.5).astype(int)
    out.to_csv(folder/'test_predictions.csv',index=False)
    result=metrics(out.y,p); result.update(fold=fold,temperature=temp,parameters=model.count_params(),latency_ms=latency_ms(model))
    s=seg_metrics(seg,test,stats,h['threshold']); s.to_csv(folder/'segmentation_per_image.csv',index=False)
    result.update({f'seg_{k}':float(v) for k,v in s.mean().items()})
    pd.DataFrame([result]).to_csv(folder/'fold_metrics.csv',index=False)
    pd.DataFrame(history).to_csv(folder/'classifier_history.csv',index=False); pd.DataFrame(seg_history).to_csv(folder/'unet_history.csv',index=False)
    model.save_weights(folder/'classifier.weights.h5')
    (folder/'config.json').write_text(json.dumps(dict(h=h,stats=stats,temperature=temp,backbones=list(backbones),roi=roi,fine_tune=FINE_TUNE),indent=2))
    # The raw image and mask remain available; keep only final weights, predictions and metadata.
    for cache in [folder/'roi_fixed',folder/'roi_final']:
        if cache.exists(): shutil.rmtree(cache)
    del model,cam,seg; keras.backend.clear_session(); gc.collect()
    return out,result,folder

def run_cv(df,source,method='mocro',joint=False,backbones=('vgg16','resnet50'),roi=True):
    data=df[df.source==source].reset_index(drop=True); outputs=[]; results=[]; folders=[]
    for fold,train,val,cal,test in grouped_splits(data):
        print(f'\n{source} | fold {fold}/{FOLDS} | {method} | joint={joint}')
        p,r,f=run_fold(source,fold,train,val,cal,test,joint,method,backbones,roi)
        outputs.append(p); results.append(r); folders.append(f)
    oof=pd.concat(outputs,ignore_index=True); table=pd.DataFrame(results)
    assert len(oof)==len(data) and oof.image.is_unique
    dest=folders[0].parent; oof.to_csv(dest/'oof_predictions.csv',index=False); table.to_csv(dest/'cv_metrics.csv',index=False)
    return dict(oof=oof,folds=table,folders=folders)
