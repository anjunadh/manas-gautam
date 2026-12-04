"""U-Net + Xception + DenseNet-121: explicit architecture from the supplied notebook.
The U-Net and classifier are trained separately; the classifier consumes a predicted lung ROI.
"""
from ..config import keras, L, SIZE, FINE_TUNE
from ..segmentation import seg_loss, dice_coef
from ..metrics import DEFAULT

NAME = 'U-Net + Xception + DenseNet-121'
BACKBONES = ('xception', 'densenet121')
METHOD = 'default'

# Lung-field segmentation (same notebook architecture for all comparisons).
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


def build_classifier(h):
    """Build this specific classifier and its Grad-CAM feature-map model."""
    inp = keras.Input((SIZE, SIZE, 3), name='lung_roi')

    # Xception feature extraction branch.
    xception_base = keras.applications.Xception(
        include_top=False, weights='imagenet', input_shape=(SIZE, SIZE, 3))
    xception_base.trainable = FINE_TUNE
    if FINE_TUNE:
        for layer in xception_base.layers[:-20]:
            layer.trainable = False
        for layer in xception_base.layers:
            if isinstance(layer, L.BatchNormalization):
                layer.trainable = False
    xception_input = L.Lambda(
        lambda z: keras.applications.xception.preprocess_input(z * 255.),
        name='xception_preprocess')(inp)
    xception_map = xception_base(xception_input, training=False)
    xception_features = L.GlobalAveragePooling2D(name='xception_gap')(xception_map)

    # DenseNet121 feature extraction branch.
    densenet121_base = keras.applications.DenseNet121(
        include_top=False, weights='imagenet', input_shape=(SIZE, SIZE, 3))
    densenet121_base.trainable = FINE_TUNE
    if FINE_TUNE:
        for layer in densenet121_base.layers[:-20]:
            layer.trainable = False
        for layer in densenet121_base.layers:
            if isinstance(layer, L.BatchNormalization):
                layer.trainable = False
    densenet121_input = L.Lambda(
        lambda z: keras.applications.densenet.preprocess_input(z * 255.),
        name='densenet121_preprocess')(inp)
    densenet121_map = densenet121_base(densenet121_input, training=False)
    densenet121_features = L.GlobalAveragePooling2D(name='densenet121_gap')(densenet121_map)

    z = L.Concatenate(name='fusion')([xception_features, densenet121_features])
    z = L.Dense(h['fusion'], activation='relu',
                kernel_regularizer=keras.regularizers.l2(h['l2']), name='projection')(z)
    z = L.Dropout(h['dropout'])(z)
    logits = L.Dense(2, dtype='float32', name='logits')(z)
    model = keras.Model(inp, logits, name='CXR_classifier')
    model.compile(keras.optimizers.Adam(h['lr']),
                  loss=keras.losses.CategoricalCrossentropy(from_logits=True),
                  metrics=['accuracy'])
    cam = keras.Model(inp, [xception_map, densenet121_map, logits])
    return model, cam

def build_model(h=None):
    """Return the classifier and Grad-CAM model; build_unet constructs the segmenter."""
    return build_classifier(DEFAULT.copy() if h is None else h)


def run(data, source='radiography'):
    """Train using default hyperparameters and grouped CV."""
    from ..training import run_cv
    return run_cv(data, source, method=METHOD, backbones=BACKBONES, roi=True)
