"""Neural Crystallization Network. The default fit uses the budget rule."""
from .src.core import fit, scores

fit_budgeted = fit
__all__ = ["fit", "fit_budgeted", "scores"]
