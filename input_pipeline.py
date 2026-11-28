from .config import *
def read_gray(path):
    with Image.open(path.decode() if isinstance(path,bytes) else str(path)) as im:
        return np.asarray(im.convert('L').resize((SIZE,SIZE),Image.Resampling.BILINEAR),np.float32)[...,None]/255.
def read_mask(path):
    with Image.open(path.decode() if isinstance(path,bytes) else str(path)) as im:
        return (np.asarray(im.convert('L').resize((SIZE,SIZE),Image.Resampling.NEAREST))>0).astype(np.float32)[...,None]
def tf_gray(p):
    x=tf.numpy_function(read_gray,[p],tf.float32); x.set_shape((SIZE,SIZE,1)); return x
def tf_mask(p):
    x=tf.numpy_function(read_mask,[p],tf.float32); x.set_shape((SIZE,SIZE,1)); return x
def fold_stats(train):
    sums=np.zeros(2,np.float64); count=0
    for path in train.image:
        x=read_gray(path); sums += [x.sum(dtype=np.float64),np.square(x).sum(dtype=np.float64)]; count+=x.size
    mean=sums[0]/count; std=np.sqrt(max(sums[1]/count-mean**2,1e-8)); return float(mean),float(std)
def paired_aug(x,m):
    # One affine transform for both, with nearest interpolation for masks.
    angle=tf.random.uniform([], -.12,.12); zoom=tf.random.uniform([], .90,1.10)
    shear=tf.random.uniform([], -.05,.05); dx=tf.random.uniform([], -8.,8.); dy=tf.random.uniform([], -8.,8.)
    c=tf.cos(angle)/zoom; s=tf.sin(angle)/zoom; b=-s+shear; mid=(SIZE-1)/2
    mat=tf.stack([c,b,mid-c*mid-b*mid+dx,s,c,mid-s*mid-c*mid+dy,0.,0.])[None,:]
    def transform(z,method):
        return tf.raw_ops.ImageProjectiveTransformV3(images=z[None],transforms=mat,output_shape=[SIZE,SIZE],interpolation=method,fill_mode='NEAREST',fill_value=0.)[0]
    x,m=transform(x,'BILINEAR'),transform(m,'NEAREST')
    return tf.cond(tf.random.uniform([])<.5,lambda:(tf.reverse(x,[1]),tf.reverse(m,[1])),lambda:(x,m))
def seg_ds(data,stats,batch=SEG_BATCH,training=False):
    ds=tf.data.Dataset.from_tensor_slices((data.image.astype(str).to_numpy(),data['mask'].astype(str).to_numpy()))
    if training: ds=ds.shuffle(min(len(data),2048),seed=SEED,reshuffle_each_iteration=True)
    def load(p,m):
        x,y=tf_gray(p),tf_mask(m)
        if training: x,y=paired_aug(x,y)
        return (x-stats[0])/stats[1],y
    return ds.map(load,num_parallel_calls=4).batch(batch).prefetch(1)
def image_ds(data,batch=SEG_BATCH):
    return tf.data.Dataset.from_tensor_slices(data.image.astype(str).to_numpy()).map(tf_gray,num_parallel_calls=4).batch(batch).prefetch(1)
