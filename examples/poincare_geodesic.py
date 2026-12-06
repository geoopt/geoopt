"""Draw the geodesic between two points in the Poincare ball."""

import matplotlib.pyplot as plt
import torch

import geoopt


manifold = geoopt.PoincareBall()
start = torch.tensor([-0.6, -0.2])
end = torch.tensor([0.5, 0.3])
t = torch.linspace(0.0, 1.0, 200).unsqueeze(-1)

with torch.no_grad():
    path = manifold.geodesic(t, start, end)

fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(path[:, 0], path[:, 1], color="tab:blue", linewidth=2, label="geodesic")
ax.scatter([start[0], end[0]], [start[1], end[1]], color="tab:red", zorder=3)
ax.text(start[0] - 0.08, start[1] - 0.08, "start")
ax.text(end[0] + 0.03, end[1] + 0.03, "end")
ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="gray", linestyle="--"))
ax.axhline(0, color="lightgray", linewidth=0.5)
ax.axvline(0, color="lightgray", linewidth=0.5)
ax.set_xlim(-1.1, 1.1)
ax.set_ylim(-1.1, 1.1)
ax.set_aspect("equal")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend()
plt.show()
