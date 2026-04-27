# This file is the "front door" of the architectures package.
# Other scripts can import from `src.architectures` without needing to know
# where the real implementation lives (factory.py, recurrent.py, etc.).
# In short: it keeps imports clean and stable.
from .factory import build_architecture

