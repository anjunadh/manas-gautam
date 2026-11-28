from .config import *
from .input_pipeline import *
def cls_ds(data,batch,training=False,roi=True):
    col='roi' if roi else 'image'
    ds=tf.data.Dataset.from_tensor_slices((data[col].astype(str).to_numpy(),data.y.to_numpy(np.int32)))
    if training: ds=ds.shuffle(min(len(data),2048),seed=SEED,reshuffle_each_iteration=True)
    def load(p,y):
        x=tf_gray(p)
        if training: x,_=paired_aug(x,tf.ones_like(x))
        return tf.repeat(x,3,axis=-1),tf.one_hot(y,2)
    return ds.map(load,num_parallel_calls=4).batch(batch).prefetch(1)

def get_model_module(backbones=('vgg16','resnet50'), method='default'):
    from .models import (proposed, unet_vgg16, unet_resnet50, unet_xception,
                         unet_densenet121, unet_vgg16_resnet50, unet_xception_densenet121)
    modules = {m.BACKBONES: m for m in (
        unet_vgg16, unet_resnet50, unet_xception, unet_densenet121,
        unet_vgg16_resnet50, unet_xception_densenet121)}
    key = tuple(backbones)
    if key not in modules:
        raise ValueError(f'Unsupported backbone configuration: {key}')
    if key == proposed.BACKBONES and method == 'mocro':
        return proposed
    return modules[key]


def build_classifier(h, backbones=('vgg16','resnet50'), method='default'):
    return get_model_module(backbones, method).build_classifier(h)

def fit_classifier(train,val,h,epochs,backbones=('vgg16','resnet50'),roi=True,method='default'):
    model,cam=build_classifier(h,backbones,method)
    history=model.fit(cls_ds(train,h['batch'],True,roi),validation_data=cls_ds(val,h['batch'],False,roi),epochs=epochs,
        callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss',patience=PATIENCE,restore_best_weights=True)],verbose=2)
    return model,cam,history.history

def logits_for(model,data,batch=16,roi=True): return model.predict(cls_ds(data,batch,False,roi),verbose=0)
def latency_ms(model,channels=3):
    x=tf.zeros((1,SIZE,SIZE,channels)); fn=tf.function(lambda z:model(z,training=False))
    for _ in range(3): fn(x).numpy()
    times=[]
    for _ in range(7):
        start=time.perf_counter(); fn(x).numpy(); times.append((time.perf_counter()-start)*1000)
    return float(np.median(times))
