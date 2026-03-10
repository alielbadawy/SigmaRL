import math
from typing import Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import torch

from sigmarl.map_manager import MapManager


class EuclideanDistance:
    """
    Class for calculating Euclidean distance with soft-min over polyline segments.
    """

    def __init__(
        self, scenario_type: str, map: Optional[MapManager] = None, kappa: float = 15 # 15 works for rectangle, but does not work for test
    ):
        self.scenario_type = scenario_type
        self.map = map
        self.kappa = float(kappa)

    def _softmin_distances(
        self, polyline: torch.Tensor, points: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute soft-min Euclidean distances from points to a polyline.

        Args:
            polyline (torch.Tensor): Shape [M, 2]
            points (torch.Tensor): Shape [N, 2]

        Returns:
            torch.Tensor: Shape [N,], soft-min distances to the polyline.
        """
        if polyline.ndim != 2 or polyline.shape[1] != 2:
            raise ValueError("polyline must have shape [M, 2]")
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("points must have shape [N, 2]")
        if polyline.shape[0] < 2:
            raise ValueError("polyline must have at least two vertices.")

        a = polyline[:-1]
        b = polyline[1:]
        ab = b - a  # [S, 2]
        ab2 = (ab**2).sum(dim=1).clamp_min(1e-12)  # [S]

        p = points.unsqueeze(1)  # [N, 1, 2]
        a_exp = a.unsqueeze(0)  # [1, S, 2]
        ab_exp = ab.unsqueeze(0)  # [1, S, 2]

        t = ((p - a_exp) * ab_exp).sum(dim=2) / ab2.unsqueeze(0)  # [N, S]
        t = t.clamp(0.0, 1.0)
        closest = a_exp + t.unsqueeze(2) * ab_exp  # [N, S, 2]
        dists = torch.norm(p - closest, dim=2)  # [N, S]

        if self.kappa <= 0:
            return dists.min(dim=1).values

        return -(1.0 / self.kappa) * torch.logsumexp(-self.kappa * dists, dim=1)

    def get_distance(self, ref_id, lanelet_id, pos):
        """
        Compute Euclidean distances from a position to the left/right boundaries
        of a reference path.
        """
        if self.map is None:
            raise ValueError("map is required for get_distance()")
        if isinstance(ref_id, torch.Tensor):
            ref_id = int(ref_id.item())
        else:
            ref_id = int(ref_id)

        left_boundary = self.map.parser.reference_paths[ref_id][
            "left_boundary_shared"
        ]
        right_boundary = self.map.parser.reference_paths[ref_id][
            "right_boundary_shared"
        ]

        if isinstance(pos, torch.Tensor):
            points = pos
        else:
            device = left_boundary.device
            points = torch.tensor(pos, device=device, dtype=left_boundary.dtype)

        if points.ndim == 1:
            points = points.unsqueeze(0)

        left_distance = self._softmin_distances(left_boundary, points)
        right_distance = self._softmin_distances(right_boundary, points)

        return (
            left_distance.detach().cpu().numpy(),
            right_distance.detach().cpu().numpy(),
        )

    def visualize_softmin_distances(
        self,
        polyline: torch.Tensor,
        xlim: Optional[Tuple[float, float]] = None,
        ylim: Optional[Tuple[float, float]] = None,
        resolution: int = 200,
        points: Optional[Union[torch.Tensor, np.ndarray]] = None,
        contour_linewidth: float = 1.8,
        ax: Optional[plt.Axes] = None,
        show: bool = True,
    ):
        """
        Visualize soft-min distances as a 2D contour plot.

        Args:
            polyline (torch.Tensor): Shape [M, 2]
            xlim (tuple): (xmin, xmax). If None, inferred from polyline.
            ylim (tuple): (ymin, ymax). If None, inferred from polyline.
            resolution (int): Grid resolution for each axis.
            points (torch.Tensor or np.ndarray): Optional points to overlay, shape [N, 2].
            ax (matplotlib.axes.Axes): Optional axis to draw on.
            show (bool): Whether to call plt.show().

        Returns:
            (fig, ax, dist_grid): Matplotlib figure/axis and distance grid as np.ndarray.
        """
        if polyline.ndim != 2 or polyline.shape[1] != 2:
            raise ValueError("polyline must have shape [M, 2]")

        device = polyline.device
        dtype = polyline.dtype

        if xlim is None or ylim is None:
            poly_np = polyline.detach().cpu().numpy()
            xmin, ymin = poly_np.min(axis=0)
            xmax, ymax = poly_np.max(axis=0)
            x_range = max(1e-6, xmax - xmin)
            y_range = max(1e-6, ymax - ymin)
            pad_x = 0.1 * x_range
            pad_y = 0.1 * y_range
            if xlim is None:
                xlim = (float(xmin - pad_x), float(xmax + pad_x))
            if ylim is None:
                ylim = (float(ymin - pad_y), float(ymax + pad_y))

        xs = np.linspace(xlim[0], xlim[1], resolution)
        ys = np.linspace(ylim[0], ylim[1], resolution)
        grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")
        grid_points = np.stack([grid_x, grid_y], axis=-1).reshape(-1, 2)
        grid_points_t = torch.tensor(grid_points, device=device, dtype=dtype)

        with torch.no_grad():
            dist = self._softmin_distances(polyline, grid_points_t)
        dist_grid = dist.reshape(resolution, resolution).detach().cpu().numpy()

        if ax is None:
            fig, ax = plt.subplots(figsize=(6, 5))
        else:
            fig = ax.figure

        cf = ax.contourf(grid_x, grid_y, dist_grid, levels=50, cmap="viridis")
        ax.contour(
            grid_x,
            grid_y,
            dist_grid,
            levels=15,
            colors="black",
            linewidths=contour_linewidth,
            alpha=0.35,
        )
        fig.colorbar(cf, ax=ax, label="soft-min distance")

        poly_np = polyline.detach().cpu().numpy()
        ax.plot(poly_np[:, 0], poly_np[:, 1], color="white", linewidth=3.5)
        ax.scatter(poly_np[:, 0], poly_np[:, 1], color="white", s=8)

        if points is not None:
            if isinstance(points, torch.Tensor):
                pts_np = points.detach().cpu().numpy()
            else:
                pts_np = np.asarray(points)
            ax.scatter(pts_np[:, 0], pts_np[:, 1], color="red", s=20)

        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"Soft-min distances (kappa={self.kappa:g})")

        if show:
            plt.show()

        return fig, ax, dist_grid

if __name__ == "__main__":
    polyline = torch.tensor([[0.0, 0.0], [5.0, 2.0], [8.0, 0.0]])
    ed = EuclideanDistance(scenario_type="demo", map=None, kappa=25)

    ed.visualize_softmin_distances(
        polyline,
        xlim=(-2, 10),
        ylim=(-3, 5),
        resolution=200,
    )
