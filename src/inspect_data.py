import tensorflow as tf
import numpy as np 

file_path = "data/raw/train-00000-of-00008"

dataset = tf.data.TFRecordDataset(file_path)

for record in dataset.take(1):
    example = tf.train.Example()
    example.ParseFromString(record.numpy())

    # print(example)

# for key, feature in example.features.feature.items():
#     print(key, feature.WhichOneof("kind"))

# global_view = example.features.feature["global_view"].float_list.value
# global_view = np.array(global_view)