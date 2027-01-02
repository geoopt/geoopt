# Hyperbolic RAG Index Compression

This example demonstrates how to use `geoopt.PoincareBall` and `expmap0` to compress vector search indexes for hierarchical codebases and documentation (RAG systems).

## Benchmark Results (on `geoopt` AST hierarchy: 377 nodes, 376 edges)

Projecting 384D `all-MiniLM-L6-v2` embeddings down to **8D** (**48x memory reduction**):

| Method | Vector Dim | Compression | Tree Recall@3 |
| :--- | :---: | :---: | :---: |
| Euclidean PCA | 8D | 48x | 0.032 |
| **Poincaré Ball (`geoopt`)** | **8D** | **48x** | **0.857** *(learned $c=0.700$)* |

## Usage

```bash
pip install sentence-transformers scikit-learn
python hyperbolic_rag_demo.py --target_dir ../../geoopt --dim 8
