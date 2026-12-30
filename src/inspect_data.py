import tensorflow as tf
import numpy as np 



def load_astronet_data(path):

    dataset = tf.data.TFRecordDataset(path)

    X = []
    y = []

    for record in dataset:

        example = tf.train.Example()
        example.ParseFromString(record.numpy())

        features = example.features.feature 

        global_view = np.array(features["global_view"].float_list.value, dtype=np.float32)

        local_view = np.array(features["local_view"].float_list.value, dtype=np.float32)

        inputs = np.concatenate((global_view, local_view))

        label = features["av_training_set"].bytes_list.value[0].decode("utf-8")

        X.append(inputs)
        y.append(label)

    X = np.array(X, dtype=np.float32)
    y = np.array(y)

    return X, y





# print(np.unique(y, return_counts=True))

# print(X.shape)
# print(y.shape)
# for key, feature in example.features.feature.items():
#     print(key, feature.WhichOneof("kind"))

# global_view = example.features.feature["global_view"].float_list.value
# global_view = np.array(global_view)
# print(global_view)