from __future__ import annotations

import sys

_configured = False


def configure_system_trust() -> None:
    """Use the Windows trust store without weakening TLS certificate verification."""
    global _configured
    if _configured or sys.platform != "win32":
        return
    import truststore

    truststore.inject_into_ssl()
    _configured = True
