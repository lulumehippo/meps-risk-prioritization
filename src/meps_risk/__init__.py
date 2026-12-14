"""Healthcare risk prioritization on MEPS longitudinal panels 27 and 28."""
__version__ = "1.0.0"


def _check_openmp() -> None:
    """LightGBM and XGBoost need the OpenMP runtime (libomp) on macOS. Fail with a clear fix."""
    import sys
    for name in ("lightgbm", "xgboost"):
        try:
            __import__(name)
        except (OSError, Exception) as exc:  # XGBoostError is not an OSError
            text = str(exc)
            if "libomp" in text or "OpenMP" in text:
                hint = ("brew install libomp" if sys.platform == "darwin"
                        else "install the OpenMP runtime (e.g. apt install libgomp1)")
                raise SystemExit(f"\n{name} cannot load the OpenMP library (libomp).\n"
                                 f"Fix: {hint}\nthen run the command again.\n") from None
            raise


_check_openmp()
