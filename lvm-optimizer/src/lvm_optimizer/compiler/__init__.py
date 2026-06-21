"""Compiler-category levers. Importing the modules registers them.

Note: ``from . import compile`` binds the submodule name ``compile`` in this
package namespace (shadowing the builtin only here); the lever function is
``compile_lever`` to avoid that shadowing at the call site.
"""

from __future__ import annotations

from . import aoti  # noqa: F401  (import for @register_lever side effect)
from . import compile  # noqa: F401  (import for @register_lever side effect)
