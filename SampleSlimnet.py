import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'

import tensorflow as tf
from tensorflow.keras.layers import BatchNormalization, Softmax
import larq as lq
import larq_zoo as lqz
import larq_compute_engine as lce


from slimnet import SlimQuickNet

quant_kwargs = dict(
kernel_quantizer= "ste_sign",
kernel_constraint= "weight_clip",
input_quantizer="ste_sign",
use_bias=False
)

NUM_CLASSES = 10

#### Build the base model by modifying the QuickNet architecture ####
base_slim = SlimQuickNet(
    section_filters=(24,48,192,384),
    section_blocks=(4,4,4,4)
)

base_slim.Trainable = True

### Build the custom classification head on top ####
x = base_slim.output
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)
x = tf.keras.layers.Reshape((1,1,x.shape[-1]))(x)

''' For the current enviornment setup and larq version, the QuantDense layer does not get binarized
increasing the overall model size. Hence, we use a 1x1 QuantConv2D layer instead of a QuantDense layer.
''' 
x = lq.layers.QuantConv2D(filters=NUM_CLASSES, kernel_size=1, **quant_kwargs)(x)
x = BatchNormalization(momentum=0.999)(x)

out = Softmax()(x)

out = tf.keras.layers.Reshape((NUM_CLASSES,))(out)

model = tf.keras.Model(inputs=base_slim.input, outputs=out)

lq.models.summary(model)


