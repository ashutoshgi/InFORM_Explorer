# InFORM Explorer

InFORM Explorer is an interactive application for investigating satellite-derived ground displacement and the representations learned by the [InFORM foundation model](https://github.com/ashutoshgi/InFORM). It provides geographic views of InSAR observations, displacement time series, embedding clusters, principal-component maps, unusual patterns, and embedding similarity.

The application runs locally with a Python API and a browser-based interface. Access to the full embedding archive enables more detailed analyses; original InSAR time-series files are required to inspect arbitrary displacement histories.

## Requirements

- Python 3.10 or newer
- Node.js 22 or newer
- The [InFORM embedding dataset](https://huggingface.co/datasets/ashutoshgi/inform-global-embeddings_v1) for embedding analysis
- Original source InSAR files for point-level displacement-history inspection

## Installation

Clone the repository:

```bash
git clone https://github.com/ashutoshgi/InFORM_Explorer.git
cd InFORM_Explorer

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
python -m pip install huggingface_hub
```

Download the global embedding dataset into a directory with sufficient disk space:

```bash
hf download ashutoshgi/inform-global-embeddings_v1 \
  --repo-type dataset \
  --local-dir ./InFORM_Global_Embeddings_F16_v0.4
```

The complete archive is approximately 99 GB in compressed Float16 HDF5 files. Access to the dataset may require authorization until its public release.

Configure the application:

```bash
cp .env.example .env
```

Edit `.env` to set `EMBEDDINGS_ROOT` to the downloaded embeddings. Set `DATA_ROOT` if you have the corresponding original InSAR products. `FOOTPRINTS_GEOJSON` can be supplied when building a geographic catalog from source products. The data paths are read-only; generated visualization files are written to `DERIVED_DIR`.

Prepare the available visualization and analysis layers:

```bash
python pipelines/build_catalog.py
python pipelines/build_embedding_viz.py
python pipelines/build_embedding_analysis.py
```

The catalog step requires the source inventory and geographic coverage inputs documented in the configuration. Some analyses will be unavailable if the corresponding input products or derived files are missing.

## Running the application

Start the Python API in one terminal:

```bash
source .venv/bin/activate
uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

In a second terminal, start the web interface:

```bash
cd frontend
npm ci
npm run dev
```

Open [http://localhost:5173](http://localhost:5173) in your browser.

## Exploring the data

Use the domain and location filters to navigate the coverage map. Selecting a point displays its available line-of-sight displacement history. The embedding views provide several complementary perspectives:

- **Clusters** group observations with similar learned temporal representations.
- **Unusualness** highlights embeddings that are less common relative to the sampled representation space.
- **PCA** shows spatial variation in embedding features through a low-dimensional projection.
- **Similar points** identifies nearby representations within the configured search index and supports visual comparison of displacement histories.

Map points and similarity indexes may represent samples of the full archive. Interpretation should account for the source acquisition periods, reference conventions, and displacement units.

## Repository structure

| Directory | Contents |
|---|---|
| `backend/` | FastAPI data access and analysis |
| `frontend/` | React, MapLibre, and Plotly interface |
| `pipelines/` | Catalog construction and embedding analysis |
| `configs/` | Dataset and application configuration |
| `data/derived/` | Generated local visualization and analysis products |

## Testing

Run the Python tests from the repository root:

```bash
python -m pytest -q
```

Check the frontend:

```bash
cd frontend
npm ci
npm run build
```

## Data and citation

[InFORM model and code](https://github.com/ashutoshgi/InFORM) · [Global embedding dataset](https://huggingface.co/datasets/ashutoshgi/inform-global-embeddings_v1)

## License and citation

InFORM Explorer is distributed under the MIT License. See the LICENSE file for details.

The InFORM foundation model and global embedding dataset are distributed separately under their respective licenses. Original InSAR products retain the access, attribution and redistribution conditions of their respective providers.

If you use InFORM Explorer in scientific research, please cite:

Tiwari, A., Shirzaei, M., et al. (2026). InFORM: InSAR Foundation Model for Observation and Risk Monitoring.

## Acknowledgements

InFORM Explorer was developed as part of the InFORM research framework at Virginia Tech, supported by the U.S. Department of Energy, Office of Science, Basic Energy Sciences, Geosciences Program, under Award No. DE-SC0021956.

We acknowledge the original satellite data providers, InSAR processing teams and developers of the open-source software used in this application.

## Related resources

- InFORM model and source code: https://github.com/ashutoshgi/InFORM
- Global InFORM embeddings: https://huggingface.co/datasets/ashutoshgi/inform-global-embeddings_v1
