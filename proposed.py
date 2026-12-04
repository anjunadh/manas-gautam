"""U-Net + VGG-16 + ResNet-50 + MO-CRO: explicit architecture from the supplied notebook.
The U-Net and classifier are trained separately; the classifier consumes a predicted lung ROI.
"""
from ..config import keras, L, SIZE, FINE_TUNE
from ..segmentation import seg_loss, dice_coef
from ..metrics import DEFAULT

NAME = 'U-Net + VGG-16 + ResNet-50 + MO-CRO'
BACKBONES = ('vgg16', 'resnet50')
METHOD = 'mocro'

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

    # VGG16 feature extraction branch.
    vgg16_base = keras.applications.VGG16(
        include_top=False, weights='imagenet', input_shape=(SIZE, SIZE, 3))
    vgg16_base.trainable = FINE_TUNE
    if FINE_TUNE:
        for layer in vgg16_base.layers[:-20]:
            layer.trainable = False
        for layer in vgg16_base.layers:
            if isinstance(layer, L.BatchNormalization):
                layer.trainable = False
    vgg16_input = L.Lambda(
        lambda z: keras.applications.vgg16.preprocess_input(z * 255.),
        name='vgg16_preprocess')(inp)
    vgg16_map = vgg16_base(vgg16_input, training=False)
    vgg16_features = L.GlobalAveragePooling2D(name='vgg16_gap')(vgg16_map)

    # ResNet50 feature extraction branch.
    resnet50_base = keras.applications.ResNet50(
        include_top=False, weights='imagenet', input_shape=(SIZE, SIZE, 3))
    resnet50_base.trainable = FINE_TUNE
    if FINE_TUNE:
        for layer in resnet50_base.layers[:-20]:
            layer.trainable = False
        for layer in resnet50_base.layers:
            if isinstance(layer, L.BatchNormalization):
                layer.trainable = False
    resnet50_input = L.Lambda(
        lambda z: keras.applications.resnet50.preprocess_input(z * 255.),
        name='resnet50_preprocess')(inp)
    resnet50_map = resnet50_base(resnet50_input, training=False)
    resnet50_features = L.GlobalAveragePooling2D(name='resnet50_gap')(resnet50_map)

    z = L.Concatenate(name='fusion')([vgg16_features, resnet50_features])
    z = L.Dense(h['fusion'], activation='relu',
                kernel_regularizer=keras.regularizers.l2(h['l2']), name='projection')(z)
    z = L.Dropout(h['dropout'])(z)
    logits = L.Dense(2, dtype='float32', name='logits')(z)
    model = keras.Model(inp, logits, name='CXR_classifier')
    model.compile(keras.optimizers.Adam(h['lr']),
                  loss=keras.losses.CategoricalCrossentropy(from_logits=True),
                  metrics=['accuracy'])
    cam = keras.Model(inp, [vgg16_map, resnet50_map, logits])
    return model, cam

def build_model(h=None):
    """Return the classifier and Grad-CAM model; build_unet constructs the segmenter."""
    return build_classifier(DEFAULT.copy() if h is None else h)


def run(data, source='radiography'):
    """Train using multi-objective Coral Reef Optimization and grouped CV."""
    from ..training import run_cv
    return run_cv(data, source, method=METHOD, backbones=BACKBONES, roi=True)
