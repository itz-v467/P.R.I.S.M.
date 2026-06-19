from __future__ import annotations

from prism.core.gateway import LLMGateway
from prism.core.config import get_settings

_gateway: LLMGateway | None = None


def get_gateway() -> LLMGateway:
    global _gateway
    if _gateway is None:
        _gateway = LLMGateway(get_settings())
    return _gateway
