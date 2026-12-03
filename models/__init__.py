from . import LSTM, MICN, TCN, Autoformer, Crossformer, DLinear, \
    ETSformer, FEDformer, FiLM, FreTS, Informer, Koopa, LightTS, \
    Nonstationary_Transformer, PatchTST, Pyraformer, Reformer, \
    TiDE, TimeMixer, TimesNet, TimeXer, Transformer, iTransformer, \
    TQNet, CycleNet

MODEL_DICT = {
    'Autoformer': Autoformer,
    'Crossformer': Crossformer,
    'CycleNet': CycleNet,
    'DLinear': DLinear,
    'ETSformer': ETSformer,
    'FEDformer': FEDformer,
    'FiLM': FiLM,
    'FreTS': FreTS,
    'Informer': Informer,
    'iTransformer': iTransformer,
    'Koopa': Koopa,
    'LightTS': LightTS,
    'LSTM': LSTM,
    'MICN': MICN,
    'Nonstationary_Transformer': Nonstationary_Transformer,
    'PatchTST': PatchTST,
    'Pyraformer': Pyraformer,
    'Reformer': Reformer,
    'TCN': TCN,
    'TiDE': TiDE,
    'TimeMixer': TimeMixer,
    'TimesNet': TimesNet,
    'TimeXer': TimeXer,
    'Transformer': Transformer,
    'TQNet': TQNet,
}
