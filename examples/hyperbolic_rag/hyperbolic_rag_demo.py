"""Example: Hyperbolic RAG Index Compression using Poincaré Ball (`geoopt`).

Demonstrates how projecting hierarchical documentation embeddings from Euclidean
space (384D) into a low-dimensional Poincaré Ball (8D) achieves 48x memory
compression while outperforming PCA in tree-structure preservation (Recall@K).
"""

import argparse
import ast
import os
from pathlib import Path
from typing import Dict, List, Tuple
import warnings

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore")

import geoopt
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
import torch
import torch.nn as nn


class PoincareProjector(nn.Module):
    """Projects Euclidean text embeddings from tangent space at origin into Poincaré ball."""

    def __init__(self, in_dim: int, out_dim: int, c: float = 1.0):
        super().__init__()
        self.manifold = geoopt.PoincareBall(c=c, learnable=True)
        hidden_dim = max(64, out_dim * 4)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tangent = torch.clamp(self.net(x), -5.0, 5.0)
        return self.manifold.expmap0(tangent)


def extract_code_hierarchy(
    root_dir: str,
) -> Tuple[List[Dict], List[Tuple[int, int]]]:
    """Parses a Python codebase (folders -> files -> classes/functions) into a tree."""
    root = Path(root_dir).resolve()
    nodes: List[Dict] = []
    edges: List[Tuple[int, int]] = []
    path_to_id = {}

    def add_node(title: str, text: str, path: str) -> int:
        idx = len(nodes)
        nodes.append({"id": idx, "title": title, "text": text, "path": path})
        return idx

    path_to_id[root] = add_node(
        f"{root.name}/", f"Root package {root.name}", str(root)
    )
    ignore = {".git", ".venv", "__pycache__", "build", "dist", "tests"}

    for curr_root, dirs, files in os.walk(root):
        dirs[:] = [
            d for d in dirs if d not in ignore and not d.startswith(".")
        ]
        curr_p = Path(curr_root)
        parent_id = path_to_id[curr_p]

        for d in dirs:
            d_p = curr_p / d
            path_to_id[d_p] = add_node(
                f"{d}/", f"Subpackage directory {d}", str(d_p)
            )
            edges.append((parent_id, path_to_id[d_p]))

        for f in files:
            if not f.endswith(".py"):
                continue
            f_p = curr_p / f
            content = f_p.read_text(encoding="utf-8", errors="ignore")
            f_id = add_node(f, f"Module {f}: {content[:500]}", str(f_p))
            edges.append((parent_id, f_id))

            try:
                tree = ast.parse(content)
                for item in tree.body:
                    if isinstance(item, (ast.ClassDef, ast.FunctionDef)):
                        doc = ast.get_docstring(item) or item.name
                        item_id = add_node(
                            f"{f}::{item.name}",
                            f"{item.name} in {f}: {doc[:400]}",
                            str(f_p),
                        )
                        edges.append((f_id, item_id))
            except SyntaxError:
                pass

    return nodes, edges


def train_poincare_index(
    raw_embs: torch.Tensor,
    edges: List[Tuple[int, int]],
    target_dim: int = 8,
    epochs: int = 300,
) -> PoincareProjector:
    device = raw_embs.device
    model = PoincareProjector(raw_embs.shape[1], target_dim, c=1.0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )

    edges_t = torch.tensor(edges, dtype=torch.long, device=device)
    rev_edges = torch.stack([edges_t[:, 1], edges_t[:, 0]], dim=1)
    all_edges = torch.cat([edges_t, rev_edges], dim=0)
    num_nodes = len(raw_embs)
    k_neg = min(12, num_nodes - 1)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        z = model(raw_embs)
        u, v = all_edges[:, 0], all_edges[:, 1]
        neg_v = torch.randint(
            0, num_nodes, (len(all_edges), k_neg), device=device
        )

        pos_d = model.manifold.dist(z[u], z[v]).unsqueeze(1)
        neg_d = model.manifold.dist(z[u].unsqueeze(1), z[neg_v])

        logits = -torch.cat([pos_d, neg_d], dim=1)
        targets = torch.zeros(len(all_edges), dtype=torch.long, device=device)
        loss = nn.CrossEntropyLoss()(logits, targets)
        loss.backward()
        optimizer.step()
        scheduler.step()

    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(
        description="Hyperbolic RAG Compression Demo"
    )
    parser.add_argument(
        "--target_dir",
        type=str,
        default="../../geoopt",
        help="Directory to index",
    )
    parser.add_argument(
        "--dim", type=int, default=8, help="Poincare ball dimension"
    )
    parser.add_argument(
        "--epochs", type=int, default=300, help="Training epochs"
    )
    args = parser.parse_args()

    torch.manual_seed(42)
    nodes, edges = extract_code_hierarchy(args.target_dir)
    print(
        f"Extracted tree: {len(nodes)} nodes, {len(edges)} edges from '{args.target_dir}'"
    )

    encoder = SentenceTransformer("all-MiniLM-L6-v2")
    raw_embs = (
        encoder.encode([n["text"] for n in nodes], convert_to_tensor=True)
        .clone()
        .detach()
    )

    # Build true graph neighbor sets for Recall@3 evaluation
    adj = {i: set() for i in range(len(nodes))}
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)

    # 1. Euclidean PCA baseline
    pca_embs = PCA(n_components=args.dim).fit_transform(raw_embs.cpu().numpy())
    pca_dist = np.linalg.norm(
        pca_embs[:, None, :] - pca_embs[None, :, :], axis=-1
    )

    # 2. Hyperbolic Poincare Index
    projector = train_poincare_index(
        raw_embs, edges, target_dim=args.dim, epochs=args.epochs
    )
    with torch.no_grad():
        hyp_embs = projector(raw_embs)
        hyp_dist = (
            projector.manifold.dist(
                hyp_embs.unsqueeze(1), hyp_embs.unsqueeze(0)
            )
            .cpu()
            .numpy()
        )

    # Evaluate tree neighborhood preservation (Recall@3)
    pca_rec, hyp_rec = [], []
    for i, neighbors in adj.items():
        if not neighbors:
            continue
        k = min(3, len(neighbors))
        pca_top = set(np.argsort(pca_dist[i])[1 : k + 1])
        hyp_top = set(np.argsort(hyp_dist[i])[1 : k + 1])
        pca_rec.append(len(neighbors & pca_top) / k)
        hyp_rec.append(len(neighbors & hyp_top) / k)

    ratio = raw_embs.shape[1] / args.dim
    print(
        f"\nCompression: {raw_embs.shape[1]}D -> {args.dim}D ({ratio:.0f}x memory reduction)"
    )
    print(f"Euclidean PCA Recall@3: {np.mean(pca_rec):.3f}")
    print(
        f"Poincare Ball Recall@3: {np.mean(hyp_rec):.3f} (learned c={projector.manifold.c.item():.3f})"
    )

    # Interactive query test
    query = "Poincare ball exponential map and Riemannian Adam optimizer"
    with torch.no_grad():
        q_emb = encoder.encode([query], convert_to_tensor=True).clone().detach()
        q_hyp = projector(q_emb)
        dists = (
            projector.manifold.dist(q_hyp, hyp_embs).squeeze(0).cpu().numpy()
        )
        top_idx = np.argsort(dists)[:3]

    print(f"\nSample Query: '{query}'")
    for rank, idx in enumerate(top_idx, 1):
        print(
            f"  {rank}. {nodes[idx]['title']} (hyperbolic dist={dists[idx]:.3f})"
        )


if __name__ == "__main__":
    main()
