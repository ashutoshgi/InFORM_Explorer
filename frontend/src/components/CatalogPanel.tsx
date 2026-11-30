import { useMemo, useState } from 'react'
import type { CatalogSummary, CorpusInfo, ProductMeta } from '../api'

export type LocationHit =
  | {
      kind: 'place'
      id: string
      label: string
      detail: string
      products: ProductMeta[]
    }
  | {
      kind: 'product'
      id: string
      label: string
      detail: string
      product: ProductMeta
    }
  | {
      kind: 'domain'
      id: string
      label: string
      detail: string
      corpusId: string
    }

type Props = {
  summary: CatalogSummary | null
  corpora: CorpusInfo[]
  products: ProductMeta[]
  selectedCorpus: string | null
  onCorpusChange: (corpusId: string | null) => void
  onZoomToCorpus: (corpusId: string | null) => void
  onFocusLocation: (hit: LocationHit) => void
  publicDemo?: boolean
}

function productLabel(p: ProductMeta) {
  return p.display_name || p.dataset
}

function scoreMatch(text: string, q: string) {
  const t = text.toLowerCase()
  if (!q) return 0
  if (t === q) return 100
  if (t.startsWith(q)) return 80
  if (t.includes(q)) return 50
  return 0
}

function buildLocationHits(
  products: ProductMeta[],
  corpora: CorpusInfo[],
  selectedCorpus: string | null,
  query: string,
): LocationHit[] {
  const q = query.trim().toLowerCase()
  if (q.length < 2) return []

  const pool = selectedCorpus
    ? products.filter((p) => p.corpus_id === selectedCorpus)
    : products

  const hits: Array<LocationHit & { score: number }> = []

  for (const c of corpora) {
    if (selectedCorpus && c.corpus_id !== selectedCorpus) continue
    const s = Math.max(scoreMatch(c.display_domain, q), scoreMatch(c.corpus_id, q))
    if (s > 0) {
      hits.push({
        kind: 'domain',
        id: `domain:${c.corpus_id}`,
        label: c.display_domain,
        detail: c.display_domain,
        corpusId: c.corpus_id,
        score: s + 20,
      })
    }
  }

  const places = new Map<string, ProductMeta[]>()
  for (const p of pool) {
    const place = (p.place_name || '').trim()
    if (!place) continue
    const s = scoreMatch(place, q)
    if (s <= 0) continue
    const list = places.get(place) || []
    list.push(p)
    places.set(place, list)
  }
  for (const [place, list] of places) {
    const domains = [...new Set(list.map((p) => p.display_domain))].slice(0, 3).join(', ')
    hits.push({
      kind: 'place',
      id: `place:${place}`,
      label: place,
      detail: domains,
      products: list,
      score: scoreMatch(place, q) + 10,
    })
  }

  for (const p of pool) {
    const label = productLabel(p)
    const s = Math.max(
      scoreMatch(label, q),
      scoreMatch(p.group_label || '', q),
      scoreMatch(p.dataset, q),
      scoreMatch(p.product_id, q),
      scoreMatch(p.place_name || '', q),
    )
    if (s <= 0) continue
    hits.push({
      kind: 'product',
      id: `product:${p.product_id}`,
      label,
      detail: p.display_domain,
      product: p,
      score: s,
    })
  }

  hits.sort((a, b) => b.score - a.score || a.label.localeCompare(b.label))

  const placesAndDomains = hits.filter((h) => h.kind !== 'product').slice(0, 6)
  const productHits = hits.filter((h) => h.kind === 'product').slice(0, 8)
  return [...placesAndDomains, ...productHits].map(({ score: _s, ...hit }) => hit)
}

export function CatalogPanel({
  summary: _summary,
  corpora,
  products,
  selectedCorpus,
  onCorpusChange,
  onZoomToCorpus,
  onFocusLocation,
  publicDemo: _publicDemo = false,
}: Props) {
  const [query, setQuery] = useState('')
  const [open, setOpen] = useState(false)

  const suggestions = useMemo(
    () => buildLocationHits(products, corpora, selectedCorpus, query),
    [products, corpora, selectedCorpus, query],
  )

  const applyHit = (hit: LocationHit) => {
    setQuery(hit.label)
    setOpen(false)
    onFocusLocation(hit)
  }

  return (
    <aside className="panel catalog-panel catalog-panel-compact">
      <header className="panel-header">
        <h1>InFORM Explorer</h1>
        <p className="subtitle">Global InSAR pretraining coverage</p>
      </header>

      <section className="filters">
        <label>
          Domain
          <select
            value={selectedCorpus ?? ''}
            onChange={(e) => {
              const id = e.target.value || null
              onCorpusChange(id)
              onZoomToCorpus(id)
            }}
          >
            <option value="">All domains</option>
            {corpora.map((c) => (
              <option key={c.corpus_id} value={c.corpus_id}>
                {c.display_domain}
              </option>
            ))}
          </select>
        </label>

        <label className="location-search">
          Find a location
          <input
            type="search"
            placeholder="Country, city, track, or source id…"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value)
              setOpen(true)
            }}
            onFocus={() => setOpen(true)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && suggestions[0]) {
                e.preventDefault()
                applyHit(suggestions[0])
              }
              if (e.key === 'Escape') setOpen(false)
            }}
            aria-autocomplete="list"
            aria-expanded={open && suggestions.length > 0}
          />
        </label>

        {open && query.trim().length >= 2 && (
          <div className="location-suggestions" role="listbox">
            {suggestions.length === 0 ? (
              <p className="hint">No matching places or products.</p>
            ) : (
              suggestions.map((hit) => (
                <button
                  key={hit.id}
                  type="button"
                  className="location-suggestion"
                  role="option"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => applyHit(hit)}
                >
                  <strong>{hit.label}</strong>
                  <small>
                    {hit.kind === 'place'
                      ? 'Place'
                      : hit.kind === 'domain'
                        ? 'Domain'
                        : 'Product'}
                    {hit.detail ? ` · ${hit.detail}` : ''}
                  </small>
                </button>
              ))
            )}
          </div>
        )}

        <button
          type="button"
          className="ghost zoom-region"
          onClick={() => onZoomToCorpus(selectedCorpus)}
        >
          Zoom to {selectedCorpus ? 'selected domain' : 'global coverage'}
        </button>
      </section>

      <section className="about-section notes">
        <h2>About InFORM</h2>
        <p>
          InFORM learns patterns from satellite measurements of ground displacement.
          Its embeddings summarize how the ground moves through time, making it possible
          to compare observations across different regions.
        </p>
        <p>
          Explore the map to view displacement histories, groups of similar patterns,
          and locations with less common behavior. These patterns do not by themselves
          identify the physical cause of deformation or indicate hazard probability.
        </p>
        <h2>Research applications</h2>
        <p>
          The InFORM research examines displacement reconstruction, gap filling,
          forecasting, and the use of learned representations in deformation and
          hazard-related analyses.
        </p>
        <p>
          The public map displays selected observations. Researchers can access the
          complete embedding dataset and locally installed Explorer for further analysis.
        </p>
        <p>
          <a href="https://github.com/ashutoshgi/InFORM_Explorer" target="_blank" rel="noreferrer">
            Explorer source and local setup
          </a>
          {' · '}
          <a href="https://huggingface.co/datasets/ashutoshgi/inform-global-embeddings_v1" target="_blank" rel="noreferrer">
            Embedding dataset
          </a>
        </p>
      </section>
    </aside>
  )
}
