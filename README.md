# Reverse Image Search with HNSW

Reverse image search on the Oxford Flowers 102 dataset using Approximate Nearest Neighbor search. The HNSW (Hierarchical Navigable Small World) index is implemented from scratch in Python and NumPy, and compared with exact search and FAISS.

**Authors:** Hana Mahmutovic, Alma Jusufbegovic

<img width="1193" height="758" alt="image" src="https://github.com/user-attachments/assets/49861238-87e7-4785-bca1-9b2f6b0c9184" />

## How it works

1. All 8,189 images (train, validation and test splits) are loaded with `torchvision`.
2. A pre-trained ResNet-50, without its classification layer, turns each image into a 2048-dimensional vector.
3. The vectors are inserted into the HNSW index.
4. A query image is embedded the same way, and the index returns the most similar images.

## Implementation

The `HNSW` class in the notebook follows Malkov and Yashunin's paper:

| Method | Paper |
|---|---|
| `insert` | Algorithm 1 |
| `_search_layer` | Algorithm 2 |
| `_select_simple` | Algorithm 3 |
| `_select_heuristic` | Algorithm 4 (without candidate extension) |
| `knn_search` | Algorithm 5 |

Set `heuristic=True` to use Algorithm 4. The default is the simple rule.

```python
index = HNSW(dim=2048, max_elements=len(vectors), M=16,
             ef_construction=200, ef_search=50, heuristic=True)
index.add_items(vectors)
ids, distances = index.knn_search(vectors[0], k=10)
```

A query taken from the dataset is returned as its own nearest neighbor.

## Results

Recall@10 and time per query at `efSearch=50` (200 queries, one at a time, Google Colab with 2 CPU cores):

| Method | Recall@10 | Time per query (ms) | Build time (s) |
|---|---|---|---|
| Brute force (NumPy) | 1.000 | 59.91 | – |
| FAISS `IndexFlatL2` (exact) | 1.000 | 6.12 | not measured |
| HNSW, simple selection (ours) | 0.994 | 2.47 | 63–67 |
| HNSW, heuristic selection (ours) | 1.000 | 2.83 | 196.6 |
| FAISS `IndexHNSWFlat` | 0.999 | 0.41 | 7.03 |

Query times vary between runs on a shared machine. Precision@10 (same flower species) is about 0.67 for both exact and approximate search, so it is limited by the image features.

## Repository structure

```
.
├── README.md
├── ann_hnsw.ipynb                    # feature extraction, HNSW, experiments
└── HNSW-ReverseImageSearch.pdf       # project report
```

## Running the project

The notebook is written for Google Colab. Its comments and printed output are in Bosnian.

1. Open `ann_hnsw_extended.ipynb` in Colab and select a GPU runtime (used for feature extraction).
2. Run the cells in order. The dataset and the ResNet-50 weights are downloaded automatically.
3. One cell saves the vectors to Google Drive (`MyDrive/NASP_projekat/`). Create that folder first, change the path, or skip the cell.
4. One cell asks you to upload your own query image. Skip it if you do not need it.
5. For the visual examples, paste the contents of `vis_examples.py` into a new cell at the end and run it.

### Requirements

Versions used for the experiments: Python 3.13, NumPy 2.4.6, PyTorch 2.14.1, torchvision 0.29.1, faiss-cpu 1.16.1. The notebook also uses Matplotlib, scikit-learn and Pillow.

```bash
pip install numpy torch torchvision faiss-cpu matplotlib scikit-learn pillow
```

Running outside Colab requires removing the `google.colab` cells.

## Dataset

[Oxford Flowers 102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/): M.-E. Nilsback and A. Zisserman, "Automated flower classification over a large number of classes", ICVGIP 2008. The dataset is not included in this repository.

## References

- Y. A. Malkov and D. A. Yashunin, "Efficient and robust approximate nearest neighbor search using hierarchical navigable small world graphs", IEEE TPAMI, 2020.
- K. He et al., "Deep residual learning for image recognition", CVPR, 2016.
- M. Douze et al., "The Faiss library", arXiv:2401.08281, 2024.

The full list is in the report.

## Use of AI tools

AI tools (Claude) were used for conceptual explanations, code drafting, report writing, literature search and figures. Details are in the report.
