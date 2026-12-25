# Copyright (c) OpenMMLab. All rights reserved.


def predictor_layers(text):
    start = text.num_hidden_layers
    count = getattr(text, 'num_nextn_predict_layers', 1)
    return range(start, start + count)


def predictor_prefixes(text):
    return tuple(f'{prefix}{i}.' for prefix in ('model.layers.', 'model.language_model.layers.')
                 for i in predictor_layers(text))
