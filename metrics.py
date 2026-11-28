from .config import *
def ece(y,p,bins=15):
    # Top-label confidence ECE, using equally spaced bins.
    conf=np.maximum(p,1-p); correct=((p>=.5)==np.asarray(y)); b=np.minimum((conf*bins).astype(int),bins-1)
    return float(sum(np.mean(b==i)*abs(correct[b==i].mean()-conf[b==i].mean()) for i in range(bins) if np.any(b==i)))
def temperature(logits,y):
    def objective(log_t): return log_loss(y,softmax(logits/np.exp(log_t),axis=1),labels=[0,1])
    result=minimize_scalar(objective,bounds=(-4,4),method='bounded'); return float(np.exp(result.x))
def metrics(y,p):
    pred=(p>=.5).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    log_odds=np.log(np.clip(p,1e-7,1-1e-7)/np.clip(1-p,1e-7,1))
    slope=LogisticRegression(C=1e6).fit(log_odds.reshape(-1,1),y).coef_[0,0]
    return dict(accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),
        specificity=tn/max(tn+fp,1),f1=f1_score(y,pred,zero_division=0),balanced_accuracy=balanced_accuracy_score(y,pred),
        mcc=matthews_corrcoef(y,pred),auroc=roc_auc_score(y,p),auprc=average_precision_score(y,p),brier=brier_score_loss(y,p),ece=ece(y,p),calibration_slope=slope)
DEFAULT={'lr':1e-3,'dropout':.5,'batch':32,'l2':1e-4,'fusion':128,'seg_lr':1e-3,'threshold':.5}
