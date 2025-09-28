from typing import Optional, Sequence
import tensorflow as tf
import larq as lq
from zookeeper import Field, factory
from larq_zoo.core import utils
from larq_zoo.core.model_factory import ModelFactory

# -------------------------------------------------------------------
# Slimmable QuickNet Factory
# -------------------------------------------------------------------
@factory
class SlimQuickNetFactory(ModelFactory):
    name = "slim_quicknet"
    # Defaults: same as QuickNetSmall
    section_blocks: Sequence[int] = Field((4, 4, 4, 4))
    section_filters: Sequence[int] = Field((32, 64, 256, 512))

    # Quantization configuration
    @property
    def input_quantizer(self):
        return lq.quantizers.SteSign(clip_value=1.25)

    @property
    def kernel_quantizer(self):
        return lq.quantizers.SteSign(clip_value=1.25)

    @property
    def kernel_constraint(self):
        return lq.constraints.WeightClip(clip_value=1.25)

    def __post_configure__(self):
        assert len(self.section_blocks) == len(self.section_filters), \
            "Length of section_blocks and section_filters must match."

    def stem_module(self, filters: int, x: tf.Tensor) -> tf.Tensor:
        """Initial downsampling stem."""
        assert filters % 4 == 0
        x = lq.layers.QuantConv2D(
            filters // 4,
            (3, 3),
            strides=2,
            padding="same",
            use_bias=False,
        )(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)

        x = lq.layers.QuantDepthwiseConv2D(
            (3, 3),
            strides=2,
            padding="same",
            use_bias=False,
        )(x)
        x = tf.keras.layers.BatchNormalization(scale=False, center=False)(x)

        x = lq.layers.QuantConv2D(
            filters, 1, use_bias=False
        )(x)
        return tf.keras.layers.BatchNormalization()(x)

    def residual_block(self, x: tf.Tensor) -> tf.Tensor:
        """Residual block: binary conv + skip connection."""
        residual = x
        x = lq.layers.QuantConv2D(
            int(x.shape[-1]),
            (3, 3),
            padding="same",
            activation="relu",
            input_quantizer=self.input_quantizer,
            kernel_quantizer=self.kernel_quantizer,
            kernel_constraint=self.kernel_constraint,
            use_bias=False,
        )(x)
        x = tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5)(x)
        return x + residual

    def transition_block(self, x: tf.Tensor, filters: int) -> tf.Tensor:
        """Downsample and change filter size."""
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.AveragePooling2D(pool_size=2, strides=2)(x)
        x = lq.layers.QuantConv2D(filters, 1, use_bias=False)(x)
        return tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5)(x)

    def build(self) -> tf.keras.models.Model:
        x = self.stem_module(self.section_filters[0], self.image_input)

        for num_blocks, filters in zip(self.section_blocks, self.section_filters):
            if filters != x.shape[-1]:
                x = self.transition_block(x, filters)
            for _ in range(num_blocks):
                x = self.residual_block(x)

        if self.include_top:
            x = tf.keras.layers.Activation("relu")(x)
            x = utils.global_pool(x)
            x = lq.layers.QuantDense(self.num_classes)(x)
            x = tf.keras.layers.Activation("softmax", dtype="float32")(x)

        return tf.keras.Model(inputs=self.image_input, outputs=x, name=self.name)

# -------------------------------------------------------------------
# Helper function to build a model with custom config
# -------------------------------------------------------------------
def SlimQuickNet(
    section_blocks=(4, 4, 4, 4),
    section_filters=(32, 64, 256, 512),
    input_shape=(256, 256, 3),
    num_classes=5,
    include_top=True,
):
    return SlimQuickNetFactory(
        input_shape=input_shape,
        num_classes=num_classes,
        include_top=include_top,
        section_blocks=section_blocks,
        section_filters=section_filters,
        weights=None,   # start from scratch
    ).build()
