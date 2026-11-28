from .config import *
from .input_pipeline import *
def dice_coef(y,p):
    y=tf.cast(y,tf.float32); p=tf.cast(p,tf.float32)
    return tf.reduce_mean((2*tf.reduce_sum(y*p,axis=[1,2,3])+1e-6)/(tf.reduce_sum(y+p,axis=[1,2,3])+1e-6))
def seg_loss(y,p): return tf.reduce_mean(keras.losses.binary_crossentropy(y,p))+1-dice_coef(y,p)
def conv_block(x,f):
    for _ in range(2):
        x=L.Conv2D(f,3,padding='same',kernel_initializer='he_normal')(x); x=L.BatchNormalization()(x); x=L.Activation('relu')(x)
    return x
def build_unet(lr=1e-3):
    inp=keras.Input((SIZE,SIZE,1)); x=inp; skips=[]
    for f in [16,32,64,128]:
        x=conv_block(x,f); skips.append(x); x=L.MaxPooling2D()(x)
    x=conv_block(x,256)
    for f,skip in zip([128,64,32,16],reversed(skips)):
        x=L.Conv2DTranspose(f,2,strides=2,padding='same')(x); x=L.Concatenate()([x,skip]); x=conv_block(x,f)
    out=L.Conv2D(1,1,activation='sigmoid',dtype='float32')(x)
    model=keras.Model(inp,out,name='UNet'); model.compile(keras.optimizers.Adam(lr),loss=seg_loss,metrics=[dice_coef]); return model
def fit_unet(train,val,stats,lr=1e-3,epochs=SEG_EPOCHS,builder=None):
    model=(builder or build_unet)(lr)
    history=model.fit(seg_ds(train,stats,training=True),validation_data=seg_ds(val,stats),epochs=epochs,
        callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss',patience=PATIENCE,restore_best_weights=True)],verbose=2)
    return model,history.history

def cache_roi(seg,data,stats,threshold,directory):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    paths=[]; k=0
    for batch in image_ds(data):
        pred=seg((batch-stats[0])/stats[1],training=False).numpy()>=threshold
        for x,m in zip(batch.numpy(),pred):
            path=directory/f'{k:06d}.png'; Image.fromarray(np.uint8(np.clip(x[...,0]*m[...,0]*255,0,255))).save(path)
            paths.append(str(path)); k+=1
    out=data.copy(); out['roi']=paths; return out

def seg_metrics(seg,data,stats,threshold):
    rows=[]
    for x,y in seg_ds(data,stats):
        pred=seg(x,training=False).numpy()>=threshold
        for a,b in zip(y.numpy()[...,0]>0,pred[...,0]):
            inter=np.logical_and(a,b).sum(); union=np.logical_or(a,b).sum(); dice=2*inter/max(a.sum()+b.sum(),1)
            if a.any() and b.any():
                ea=a^binary_erosion(a); eb=b^binary_erosion(b)
                d=np.r_[distance_transform_edt(~ea)[eb],distance_transform_edt(~eb)[ea]]; hd=float(np.percentile(d,95))
            else: hd=float(np.hypot(SIZE,SIZE)) # explicit finite penalty for empty predictions
            rows.append(dict(iou=inter/max(union,1),dice=dice,sensitivity=inter/max(a.sum(),1),hd95=hd,failure=float(dice<FAIL_DICE)))
    return pd.DataFrame(rows)
