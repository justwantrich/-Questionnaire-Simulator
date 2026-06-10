"""Compatibility shims for third-party libraries.

``factor_analyzer`` (<=0.5.x) calls ``sklearn.check_array(..., force_all_finite=...)``.
scikit-learn renamed that argument to ``ensure_all_finite`` and removed the old name
in 1.8+, which raises ``TypeError`` on every ``FactorAnalyzer.fit``. This shim wraps
the imported ``check_array`` so both old and new scikit-learn versions work.
"""
from __future__ import annotations

_INSTALLED = False


def install_factor_analyzer_patch() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    try:
        import factor_analyzer.factor_analyzer as fa

        original = fa.check_array

        def patched(*args, **kwargs):
            if "force_all_finite" in kwargs:
                value = kwargs.pop("force_all_finite")
                try:
                    return original(*args, ensure_all_finite=value, **kwargs)
                except TypeError:
                    return original(*args, force_all_finite=value, **kwargs)
            return original(*args, **kwargs)

        fa.check_array = patched
        _INSTALLED = True
    except Exception:
        # If factor_analyzer is unavailable or already compatible, do nothing.
        _INSTALLED = True
