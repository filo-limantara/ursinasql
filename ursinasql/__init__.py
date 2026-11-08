"""
UrsinaSQL: Unified Relational System for Intelligent Neuro-symbolic Analytics & Relational Deep Learning Compiler.

This module provides the primary public API entry points:
- `connect(...)`: Standard DB-API 2.0 connection factory
- `UrsinasConnection`: PEP 249 compliant database connection
- `UrsinasCursor`: PEP 249 compliant database cursor
- `compiler`: Core compiler module (ursina_sql.ursinasqlv2)
- `UrsinaSQL`: Compiler instance class
- `ppsqldfx`: Direct DataFrame execution function
- `SQLGlotPPTranspiler`: SQL transpiler instance
- `dbapi`: DB-API 2.0 interface module
"""
from typing import Any, Optional

import ursinas_dbapi as dbapi
from ursinas_dbapi import (
    connect,
    UrsinasConnection,
    UrsinasCursor,
    explain_prediction,
    explain_predict,
)
from ursina_sql.ursinasqlv2 import UrsinaSQL, ppsqldfx, connect as memdb_connect
from ursina_sql.transpiler import SQLGlotPPTranspiler

from ursinas_core.context import (
    UrsinasContext,
    get_default_context,
    set_default_context,
    reset_default_context,
)

__version__ = "0.1.0"
__all__ = [
    "connect",
    "UrsinasConnection",
    "UrsinasCursor",
    "explain_prediction",
    "explain_predict",
    "UrsinaSQL",
    "ppsqldfx",
    "SQLGlotPPTranspiler",
    "dbapi",
    "UrsinasContext",
    "get_default_context",
    "set_default_context",
    "reset_default_context",
    "__version__",
]
