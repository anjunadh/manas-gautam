from .config import *
from .metrics import *
from .classifier import *
from .segmentation import *
def summarize_cv(table):
    cols=[c for c in table.select_dtypes(include='number').columns if c!='fold']
    a=table[cols]; mean=a.mean(); sd=a.std(ddof=1); half=t.ppf(.975,len(a)-1)*sd/np.sqrt(len(a))
    return pd.DataFrame({'mean':mean,'sd':sd,'ci95_low':mean-half,'ci95_high':mean+half})
def summarize_runs(runs):
    for name,run in runs.items():
        summary=summarize_cv(run['folds']); print(name,'fold-level summary (proportions unless otherwise specified)'); display(summary.round(5))
        summary.to_csv(run['folders'][0].parent/'summary.csv')
        print(classification_report(run['oof'].y,run['oof'].pred,target_names=['Normal','COVID-19'],zero_division=0))
    # Fold-level t intervals are descriptive; overlapping training folds violate independence assumptions.
def plot_discrimination(runs):
    for source,run in runs.items():
        oof=run['oof']; y=oof.y.to_numpy(); p=oof.p.to_numpy(); pred=oof.pred.to_numpy()
        dest=run['folders'][0].parent
        pd.DataFrame(confusion_matrix(y,pred,labels=[0,1]),index=['Normal','COVID-19'],columns=['Normal','COVID-19']).to_csv(dest/'Table_confusion_matrix.csv')
        fpr0,tpr0,thr0=roc_curve(y,p); pd.DataFrame(dict(fpr=fpr0,tpr=tpr0,threshold=thr0)).to_csv(dest/'Table_roc_points.csv',index=False)
        pr0,re0,th0=precision_recall_curve(y,p); pd.DataFrame(dict(precision=pr0,recall=re0,threshold=np.r_[th0,np.nan])).to_csv(dest/'Table_pr_points.csv',index=False)
        fig,ax=plt.subplots(figsize=(5,4)); sns.heatmap(confusion_matrix(y,pred,labels=[0,1]),annot=True,fmt='d',cmap='Blues',xticklabels=['Normal','COVID-19'],yticklabels=['Normal','COVID-19'],ax=ax)
        ax.set(xlabel='Predicted',ylabel='Actual',title=f'{source} | out-of-fold confusion matrix'); plt.tight_layout(); fig.savefig(run['folders'][0].parent/'Figure_01_confusion_matrix.png',dpi=180); plt.close(fig)
        fig,ax=plt.subplots(figsize=(6,5))
        for fold,g in oof.groupby('fold'):
            fpr,tpr,_=roc_curve(g.y,g.p); ax.plot(fpr,tpr,alpha=.35,label=f'Fold {fold}: {roc_auc_score(g.y,g.p):.3f}')
        fpr,tpr,_=roc_curve(y,p); ax.plot(fpr,tpr,lw=2.5,label=f'Pooled OOF AUROC={roc_auc_score(y,p):.3f}'); ax.plot([0,1],[0,1],'k--'); ax.set(xlabel='False positive rate',ylabel='True positive rate',title=f'{source} | ROC'); ax.legend(); plt.tight_layout(); fig.savefig(run['folders'][0].parent/'Figure_02_roc.png',dpi=180); plt.close(fig)
        fig,ax=plt.subplots(figsize=(6,5)); pr,re,_=precision_recall_curve(y,p); ax.plot(re,pr,label=f'Average precision={average_precision_score(y,p):.3f}'); ax.axhline(y.mean(),ls='--',color='gray'); ax.set(xlabel='Recall',ylabel='Precision',title=f'{source} | PR curve'); ax.legend(); plt.tight_layout(); fig.savefig(run['folders'][0].parent/'Figure_03_pr.png',dpi=180); plt.close(fig)
def plot_training_calibration(runs):
    for source,run in runs.items():
        directory=run['folders'][0]; hist=pd.read_csv(directory/'classifier_history.csv'); sh=pd.read_csv(directory/'unet_history.csv')
        fig,axs=plt.subplots(1,3,figsize=(15,4))
        for col in ['loss','val_loss']: axs[0].plot(hist.index+1,hist[col],label=col); axs[2].plot(sh.index+1,sh[col],label=col)
        for col in ['accuracy','val_accuracy']: axs[1].plot(hist.index+1,hist[col],label=col)
        for ax,title in zip(axs,['Classifier loss','Classifier accuracy','U-Net loss']): ax.set(xlabel='Epoch',title=f'{source}: {title}'); ax.legend()
        plt.tight_layout(); fig.savefig(directory.parent/'Figure_04_training_curves.png',dpi=180); plt.close(fig)
        oof=run['oof']; fig,ax=plt.subplots(figsize=(6,5)); ax.plot([0,1],[0,1],'k--',label='Perfect calibration')
        for col,label in [('p_raw','Before scaling'),('p','After scaling')]:
            frac,avg=calibration_curve(oof.y,oof[col],n_bins=15,strategy='uniform'); ax.plot(avg,frac,'o-',label=label)
            print(source,label,{k:metrics(oof.y,oof[col].to_numpy())[k] for k in ['auroc','brier','ece','calibration_slope']})
        ax.set(xlabel='Mean predicted COVID probability',ylabel='Observed COVID frequency',title='Reliability diagram'); ax.legend(); plt.tight_layout(); fig.savefig(directory.parent/'Figure_05_reliability.png',dpi=180); plt.close(fig)
def restore_fold(folder):
    cfg=json.loads((folder/'config.json').read_text()); keras.backend.clear_session()
    seg=build_unet(cfg['h']['seg_lr']); seg.load_weights(folder/'unet.weights.h5')
    model,cam=build_classifier(cfg['h'],tuple(cfg['backbones'])); model.load_weights(folder/'classifier.weights.h5')
    return cfg,seg,model,cam

def gradcam(cam,x,class_id=1):
    with tf.GradientTape() as tape:
        tape.watch(x); outputs=cam(x,training=False); maps=outputs[:-1]; logits=outputs[-1]; score=logits[:,class_id]
    grads=tape.gradient(score,maps); heat=[]
    for fmap,grad in zip(maps,grads):
        if grad is None: raise RuntimeError('Grad-CAM gradient disconnected')
        weights=tf.reduce_mean(grad,axis=[1,2],keepdims=True); a=tf.nn.relu(tf.reduce_sum(fmap*weights,axis=-1))[0]
        a=tf.image.resize(a[...,None],(SIZE,SIZE))[...,0].numpy(); heat.append(a/max(float(a.max()),1e-8))
    return heat
def plot_explanations(runs):
    for source,run in runs.items():
        cfg,seg,model,cam=restore_fold(run['folders'][0]); examples=run['oof'].query('fold==1').groupby('y',group_keys=False).sample(n=2,random_state=SEED)
        fig,axes=plt.subplots(len(examples),6,figsize=(18,3*len(examples)),squeeze=False)
        for ax,(_,r) in zip(axes,examples.iterrows()):
            x=read_gray(r.image); gt=read_mask(r['mask']); mp=seg((x[None]-cfg['stats'][0])/cfg['stats'][1],training=False).numpy()[0]; mask=mp>=cfg['h']['threshold']; roi=x*mask
            inp=tf.convert_to_tensor(np.repeat(roi[None],3,axis=-1)); heat=gradcam(cam,inp,int(r.pred))
            for a,v,label in zip(ax[:4],[x,gt,mask,roi],['CXR','Reference lung mask','Predicted lung mask','Predicted ROI']): a.imshow(v[...,0],cmap='gray'); a.set_title(label); a.axis('off')
            for a,h,name in zip(ax[4:],heat,cfg['backbones']): a.imshow(x[...,0],cmap='gray'); a.imshow(h,cmap='jet',alpha=.4,vmin=0,vmax=1); a.set_title(f'{name} CAM: p={r.p:.2f}'); a.axis('off')
        plt.tight_layout(); fig.savefig(run['folders'][0].parent/'Figure_06_gradcam_segmentation.png',dpi=180); plt.close(fig)
        del seg,model,cam
    # Grad-CAM is qualitative attribution, not validated COVID lesion segmentation.

