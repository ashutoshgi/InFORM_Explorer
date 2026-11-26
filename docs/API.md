# InFORM Explorer API

Base URL: `http://127.0.0.1:8000`

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Service + catalog readiness |
| GET | `/api/summary` | Archive summary and per-corpus counts |
| GET | `/api/corpora` | Domain list |
| GET | `/api/catalog?corpus_id=&q=` | Product metadata |
| GET | `/api/products/{product_id}` | Single product |
| GET | `/api/coverage/footprints?corpus_id=` | Training footprint GeoJSON |
| GET | `/api/coverage/centers?corpus_id=` | Product-center points |
| GET | `/api/coverage/domains?corpus_id=` | Domain aggregate polygons |
| GET | `/api/coverage/points?corpus_id=&product_id=` | Sampled NetCDF point GeoJSON |
| GET | `/api/timeseries?product_id=&point_id=&reference_mode=&display_unit=` | One-point LOS history |
| GET | `/api/embeddings/status` | Local archive + PCA layer readiness |
| GET | `/api/embeddings/reconcile` | ARC audit vs local manifest vs catalog join |
| GET | `/api/embeddings/grid?resolution=1deg\|0p25deg` | Precomputed PCA grid aggregates |
| GET | `/api/embeddings/product-means?corpus_id=` | Product-mean PCA colors |
| GET | `/api/embeddings/samples?west=&south=&east=&north=` | Lazy bbox samples (capped; not full archive) |
| GET | `/api/embeddings/point?product_id=&point_id=` | Single embedded point + PCA color |
| GET | `/api/analysis/status` | Offline NN/cluster/unusualness readiness |
| GET | `/api/analysis/similar?product_id=&point_id=&scope=&k=` | Cosine nearest neighbors + LOS histories |
| GET | `/api/analysis/clusters` | Cluster list + k-selection rationale |
| GET | `/api/analysis/clusters/{id}` | Representatives + descriptors + series |
| GET | `/api/analysis/cluster-map` | Cluster-colored sample points |
| GET | `/api/analysis/unusual-map` | High unusualness percentile points |
| GET | `/api/analysis/explain` | Educational embedding explanation copy |

Interactive docs: `/docs`
