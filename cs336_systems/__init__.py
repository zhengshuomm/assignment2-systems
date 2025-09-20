import importlib.metadata

__version__ = importlib.metadata.version("cs336-systems")

# Import main components
from .flash_attention import FlashAttentionPyTorch, FlashAttentionTriton
from .ddp import DDPIndividualParameters, DDPBucketed
from .sharded_optimizer import ShardedOptimizer, get_sharded_optimizer

__all__ = [
    'FlashAttentionPyTorch',
    'FlashAttentionTriton', 
    'DDPIndividualParameters',
    'DDPBucketed',
    'ShardedOptimizer',
    'get_sharded_optimizer'
]