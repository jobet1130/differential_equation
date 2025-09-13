import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
from typing import Dict, Any, Optional, Tuple, List
import tensorflow as tf
import pandas as pd
from pathlib import Path

def plot_solution_3d(
    x: np.ndarray,
    t: np.ndarray,
    u: np.ndarray,
    title: str = "Solution u(x,t)",
    xlabel: str = "x",
    ylabel: str = "t",
    zlabel: str = "u(x,t)",
    save_path: Optional[Path] = None,
    show: bool = True
) -> None:
    """
    Create a 3D surface plot of the solution u(x,t).
    
    Args:
        x: 1D array of spatial coordinates
        t: 1D array of time coordinates
        u: 2D array of solution values with shape (len(x), len(t))
        title: Plot title
        xlabel: Label for x-axis
        ylabel: Label for y-axis
        zlabel: Label for z-axis
        save_path: If provided, save the plot to this path
        show: Whether to display the plot
    """
    # Create meshgrid for 3D plotting
    T, X = np.meshgrid(t, x)
    
    # Create figure and 3D axis
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Create surface plot
    surf = ax.plot_surface(
        X, T, u, cmap=cm.viridis,
        linewidth=0, antialiased=True, alpha=0.8
    )
    
    # Add labels and title
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_zlabel(zlabel, fontsize=12)
    ax.set_title(title, fontsize=14, pad=20)
    
    # Add colorbar
    fig.colorbar(surf, shrink=0.6, aspect=10, pad=0.1)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save or show the plot
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    if show:
        plt.show()
    
    plt.close()


def plot_prediction_comparison(
    x: np.ndarray,
    t: np.ndarray,
    u_true: np.ndarray,
    u_pred: np.ndarray,
    t_idx: int = -1,
    title: str = "Prediction Comparison",
    xlabel: str = "x",
    ylabel: str = "u(x,t)",
    labels: Tuple[str, str] = ("True", "Predicted"),
    save_path: Optional[Path] = None,
    show: bool = True
) -> None:
    """
    Plot a comparison between true and predicted solutions at a specific time.
    
    Args:
        x: 1D array of spatial coordinates
        t: 1D array of time coordinates
        u_true: 2D array of true solution values with shape (len(x), len(t))
        u_pred: 2D array of predicted solution values with shape (len(x), len(t))
        t_idx: Index of the time step to plot (-1 for last time step)
        title: Plot title
        xlabel: Label for x-axis
        ylabel: Label for y-axis
        labels: Tuple of (true_label, pred_label) for the legend
        save_path: If provided, save the plot to this path
        show: Whether to display the plot
    """
    # Select time step
    t_val = t[t_idx]
    
    # Create figure
    plt.figure(figsize=(10, 6))
    
    # Plot true and predicted solutions
    plt.plot(x, u_true[:, t_idx], 'b-', linewidth=2, label=labels[0])
    plt.plot(x, u_pred[:, t_idx], 'r--', linewidth=2, label=labels[1])
    
    # Add labels and title
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(f"{title} (t = {t_val:.2f})", fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save or show the plot
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    if show:
        plt.show()
    
    plt.close()


def plot_error_heatmap(
    x: np.ndarray,
    t: np.ndarray,
    error: np.ndarray,
    title: str = "Prediction Error",
    xlabel: str = "x",
    ylabel: str = "t",
    cmap: str = "viridis",
    save_path: Optional[Path] = None,
    show: bool = True
) -> None:
    """
    Create a heatmap of the prediction error.
    
    Args:
        x: 1D array of spatial coordinates
        t: 1D array of time coordinates
        error: 2D array of error values with shape (len(x), len(t))
        title: Plot title
        xlabel: Label for x-axis
        ylabel: Label for y-axis
        cmap: Colormap for the heatmap
        save_path: If provided, save the plot to this path
        show: Whether to display the plot
    """
    # Create figure
    plt.figure(figsize=(10, 6))
    
    # Create heatmap
    plt.imshow(
        error.T, 
        aspect='auto', 
        origin='lower',
        extent=[x.min(), x.max(), t.min(), t.max()],
        cmap=cmap
    )
    
    # Add colorbar
    cbar = plt.colorbar()
    cbar.set_label('Error', rotation=270, labelpad=15)
    
    # Add labels and title
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=14)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save or show the plot
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    if show:
        plt.show()
    
    plt.close()


def plot_loss_history(
    history: Dict[str, List[float]],
    title: str = "Training History",
    ylabel: str = "Loss",
    logy: bool = True,
    save_path: Optional[Path] = None,
    show: bool = True
) -> None:
    """
    Plot training and validation loss history.
    
    Args:
        history: Dictionary containing training history (should have 'loss' and 'val_loss' keys)
        title: Plot title
        ylabel: Label for y-axis
        logy: Whether to use logarithmic scale for y-axis
        save_path: If provided, save the plot to this path
        show: Whether to display the plot
    """
    # Create figure
    plt.figure(figsize=(10, 6))
    
    # Plot training and validation loss
    epochs = range(1, len(history['loss']) + 1)
    
    plt.plot(epochs, history['loss'], 'b-', label='Training Loss')
    
    if 'val_loss' in history:
        plt.plot(epochs, history['val_loss'], 'r-', label='Validation Loss')
    
    # Add labels and title
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=14)
    
    if logy:
        plt.yscale('log')
    
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save or show the plot
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    if show:
        plt.show()
    
    plt.close()


def plot_multiple_solutions(
    x: np.ndarray,
    t: np.ndarray,
    solutions: Dict[str, np.ndarray],
    title: str = "Solution Comparison",
    xlabel: str = "x",
    ylabel: str = "u(x,t)",
    t_indices: Optional[List[int]] = None,
    n_cols: int = 3,
    figsize: Tuple[float, float] = (15, 10),
    save_path: Optional[Path] = None,
    show: bool = True
) -> None:
    """
    Plot multiple solutions at different time steps.
    
    Args:
        x: 1D array of spatial coordinates
        t: 1D array of time coordinates
        solutions: Dictionary of {label: solution_array} where each solution_array
                  has shape (len(x), len(t))
        title: Plot title
        xlabel: Label for x-axis
        ylabel: Label for y-axis
        t_indices: List of time indices to plot (if None, plot first, middle, and last)
        n_cols: Number of columns in the subplot grid
        figsize: Figure size (width, height)
        save_path: If provided, save the plot to this path
        show: Whether to display the plot
    """
    if t_indices is None:
        # Default to first, middle, and last time steps
        t_indices = [0, len(t) // 2, -1]
    
    n_plots = len(t_indices)
    n_rows = (n_plots + n_cols - 1) // n_cols
    
    # Create figure and subplots
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
    
    # Flatten axes for easier iteration
    axes = axes.flatten()
    
    # Plot each time step
    for i, t_idx in enumerate(t_indices):
        if i >= len(axes):
            break
            
        ax = axes[i]
        t_val = t[t_idx]
        
        # Plot each solution
        for label, u in solutions.items():
            ax.plot(x, u[:, t_idx], label=label, linewidth=2)
        
        # Add labels and title
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(f"t = {t_val:.2f}", fontsize=12)
        ax.grid(True, alpha=0.3)
        
        # Add legend to the first subplot only
        if i == 0:
            ax.legend(fontsize=8, loc='upper right')
    
    # Remove any empty subplots
    for i in range(n_plots, len(axes)):
        fig.delaxes(axes[i])
    
    # Add main title
    plt.suptitle(title, fontsize=16, y=1.02)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save or show the plot
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    if show:
        plt.show()
    
    plt.close()
