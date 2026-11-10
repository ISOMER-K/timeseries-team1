"""Small masked spatial-temporal graph model on the verified role-joint subset."""

from __future__ import annotations

import numpy as np

from prefix_data import ROLE_JOINTS


ROLE_SKELETON_EDGES = (
    ("glove_shoulder", "glove_elbow"),
    ("glove_elbow", "glove_wrist"),
    ("throw_shoulder", "throw_elbow"),
    ("throw_elbow", "throw_wrist"),
    ("glove_shoulder", "throw_shoulder"),
    ("glove_shoulder", "lead_hip"),
    ("throw_shoulder", "back_hip"),
    ("lead_hip", "back_hip"),
    ("lead_hip", "lead_knee"),
    ("lead_knee", "lead_ankle"),
    ("back_hip", "back_knee"),
    ("back_knee", "back_ankle"),
)


def build_role_adjacency(joint_names=ROLE_JOINTS) -> np.ndarray:
    """Return a symmetric role-joint graph with self-loops in exact source order."""
    names = tuple(str(name) for name in joint_names)
    if names != ROLE_JOINTS:
        raise ValueError("ST-GCN requires the source-verified ROLE_JOINTS node order")
    index = {name: position for position, name in enumerate(names)}
    adjacency = np.eye(len(names), dtype=np.float32)
    for left, right in ROLE_SKELETON_EDGES:
        if left not in index or right not in index or left == right:
            raise ValueError("ST-GCN skeleton contains an invalid role-joint edge")
        adjacency[index[left], index[right]] = 1.0
        adjacency[index[right], index[left]] = 1.0
    if not np.array_equal(adjacency, adjacency.T) or not np.all(np.diag(adjacency) == 1.0):
        raise RuntimeError("ST-GCN adjacency must be symmetric and include all self loops")
    return adjacency


def build_small_stgcn(n_node_features: int, n_classes: int, adjacency=None):
    """Build a two-block ST-GCN whose spatial and temporal operations respect masks."""
    import torch
    from torch import nn

    if n_node_features < 1 or n_classes < 2:
        raise ValueError("ST-GCN requires positive node inputs and at least two classes")
    graph = build_role_adjacency() if adjacency is None else np.asarray(adjacency, dtype=np.float32)
    if graph.shape != (len(ROLE_JOINTS), len(ROLE_JOINTS)) or not np.array_equal(graph, graph.T):
        raise ValueError("ST-GCN adjacency must be symmetric and match the 12 role nodes")
    if not np.all(np.diag(graph) == 1) or np.any(graph < 0):
        raise ValueError("ST-GCN adjacency requires nonnegative weights and a self-loop per node")

    class SmallSTGCN(nn.Module):
        def __init__(self):
            super().__init__()
            hidden = 16
            self.spatial1 = nn.Linear(n_node_features, hidden)
            self.temporal1 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
            self.spatial2 = nn.Linear(hidden, hidden)
            self.temporal2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, dilation=1)
            self.output = nn.Linear(hidden, n_classes)
            self.activation = nn.GELU()
            self.register_buffer("adjacency", torch.tensor(graph, dtype=torch.float32))

        def _spatial_mean(self, values, node_mask):
            valid_neighbors = node_mask.unsqueeze(-2).to(values.dtype)
            weights = self.adjacency.view(1, 1, len(ROLE_JOINTS), len(ROLE_JOINTS)) * valid_neighbors
            numerator = torch.einsum("btvw,btwf->btvf", weights, values)
            denominator = weights.sum(dim=-1).unsqueeze(-1).clamp_min(1.0)
            output = numerator / denominator
            return output * node_mask.unsqueeze(-1).to(output.dtype)

        def _temporal(self, values, node_mask, frame_mask, layer):
            batch, frames, nodes, channels = values.shape
            flattened = values.permute(0, 2, 3, 1).reshape(batch * nodes, channels, frames)
            transformed = layer(flattened)
            transformed = transformed.reshape(batch, nodes, -1, frames).permute(0, 3, 1, 2)
            transformed = self.activation(transformed)
            effective_mask = node_mask & frame_mask.unsqueeze(-1)
            return transformed * effective_mask.unsqueeze(-1).to(transformed.dtype)

        def forward(self, node_values, node_mask, frame_mask):
            if node_values.ndim != 4 or node_values.shape[2] != len(ROLE_JOINTS):
                raise ValueError("ST-GCN input must be batch × time × 12 nodes × channels")
            if node_mask.shape != node_values.shape[:3] or frame_mask.shape != node_values.shape[:2]:
                raise ValueError("ST-GCN node/frame masks must match the input axes")
            effective_nodes = node_mask & frame_mask.unsqueeze(-1)
            values = node_values * effective_nodes.unsqueeze(-1).to(node_values.dtype)
            hidden = self.activation(self.spatial1(self._spatial_mean(values, effective_nodes)))
            hidden = hidden * effective_nodes.unsqueeze(-1).to(hidden.dtype)
            hidden = self._temporal(hidden, effective_nodes, frame_mask, self.temporal1)
            hidden = self.activation(self.spatial2(self._spatial_mean(hidden, effective_nodes)))
            hidden = hidden * effective_nodes.unsqueeze(-1).to(hidden.dtype)
            hidden = self._temporal(hidden, effective_nodes, frame_mask, self.temporal2)
            node_weights = effective_nodes.unsqueeze(-1).to(hidden.dtype)
            per_frame = (hidden * node_weights).sum(dim=2) / node_weights.sum(dim=2).clamp_min(1.0)
            frame_weights = frame_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (per_frame * frame_weights).sum(dim=1) / frame_weights.sum(dim=1).clamp_min(1.0)
            return self.output(pooled)

    return SmallSTGCN()
