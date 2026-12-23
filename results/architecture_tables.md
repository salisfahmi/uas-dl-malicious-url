### Proposed (Conv1D + BiGRU + Dense)

| Layer Name         | Layer Type         | Output Shape     | Activation                |   Parameters |
|:-------------------|:-------------------|:-----------------|:--------------------------|-------------:|
| url_char_input     | InputLayer         | (None, 200)      | -                         |            0 |
| char_embedding     | Embedding          | (None, 200, 64)  | -                         |        16448 |
| conv1d_local_ngram | Conv1D             | (None, 200, 128) | relu                      |        41088 |
| maxpool_1d         | MaxPooling1D       | (None, 100, 128) | -                         |            0 |
| bigru_sequence     | Bidirectional(GRU) | (None, 128)      | tanh (recurrent: sigmoid) |        74496 |
| dense_fusion       | Dense              | (None, 64)       | relu                      |         8256 |
| dropout_reg        | Dropout            | (None, 64)       | -                         |            0 |
| output_softmax     | Dense              | (None, 4)        | softmax                   |          260 |

### Variation 1 (No Conv1D: BiGRU + Dense)

| Layer Name     | Layer Type         | Output Shape    | Activation                |   Parameters |
|:---------------|:-------------------|:----------------|:--------------------------|-------------:|
| url_char_input | InputLayer         | (None, 200)     | -                         |            0 |
| char_embedding | Embedding          | (None, 200, 64) | -                         |        16448 |
| bigru_sequence | Bidirectional(GRU) | (None, 128)     | tanh (recurrent: sigmoid) |        49920 |
| dense_fusion   | Dense              | (None, 64)      | relu                      |         8256 |
| dropout_reg    | Dropout            | (None, 64)      | -                         |            0 |
| output_softmax | Dense              | (None, 4)       | softmax                   |          260 |

### Variation 2 (Pure CNN: 2xConv1D + Dense)

| Layer Name        | Layer Type         | Output Shape     | Activation   |   Parameters |
|:------------------|:-------------------|:-----------------|:-------------|-------------:|
| url_char_input    | InputLayer         | (None, 200)      | -            |            0 |
| char_embedding    | Embedding          | (None, 200, 64)  | -            |        16448 |
| conv1d_block1     | Conv1D             | (None, 200, 128) | relu         |        41088 |
| maxpool_1d        | MaxPooling1D       | (None, 100, 128) | -            |            0 |
| conv1d_block2     | Conv1D             | (None, 100, 128) | relu         |        49280 |
| global_maxpool_1d | GlobalMaxPooling1D | (None, 128)      | -            |            0 |
| dense_fusion      | Dense              | (None, 64)       | relu         |         8256 |
| dropout_reg       | Dropout            | (None, 64)       | -            |            0 |
| output_softmax    | Dense              | (None, 4)        | softmax      |          260 |
