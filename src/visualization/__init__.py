"""
Visualization tools for PINNs results and analysis.

This module provides functions for plotting and visualizing the results of
Physics-Informed Neural Networks, including solution surfaces, error analysis,
and training metrics.
"""

from .plot_utils import (
    plot_solution_3d,
    plot_prediction_comparison,
    plot_error_heatmap,
    plot_loss_history,
    plot_multiple_solutions
)

__all__ = [
    'plot_solution_3d',
    'plot_prediction_comparison',
    'plot_error_heatmap',
    'plot_loss_history',
    'plot_multiple_solutions'
]
