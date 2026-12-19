"""Keep TensorFlow's input/video utilities on CPU while JAX owns the GPU."""


def configure_tensorflow_cpu():
    """Call before initializing either framework's accelerator workloads.

    Fail explicitly if TensorFlow has already initialized a GPU; silently
    continuing would leave two frameworks competing for accelerator memory.
    """
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    return tf
