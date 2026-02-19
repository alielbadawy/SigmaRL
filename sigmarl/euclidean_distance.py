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

    def __init__(self, scenario_type: str, map: MapManager, kappa: float = 20.0):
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

