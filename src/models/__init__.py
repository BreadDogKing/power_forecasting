from .lstm import LSTMForecaster
from .transformer import TransformerForecaster
from .cnn_transformer import CNNTransformerForecaster
from .common import QueryDecoderHead

MODEL_REGISTRY = {
    "lstm": LSTMForecaster,
    "transformer": TransformerForecaster,
    "cnn_transformer": CNNTransformerForecaster,
}

__all__ = [
    "LSTMForecaster",
    "TransformerForecaster",
    "CNNTransformerForecaster",
    "QueryDecoderHead",
    "MODEL_REGISTRY",
]
