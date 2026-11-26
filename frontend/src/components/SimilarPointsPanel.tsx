import { useEffect, useState } from 'react'
import createPlotlyComponent from 'react-plotly.js/factory'
import Plotly from 'plotly.js-dist-min'
import {
  fetchSimilarPoints,
  type SimilarNeighbor,
  type SimilarResponse,
  type SimilarityScope,
} from '../api'
import type { SelectedPoint } from './CoverageMap'

const Plot = createPlotlyComponent(Plotly as never)

type Props = {
  selected: SelectedPoint | null
  onFocusNeighbor: (n: SimilarNeighbor) => void
  onNeighborsChanged?: (neighbors: SimilarNeighbor[]) => void
}

const SCOPES: { id: SimilarityScope; label: string }[] = [
  { id: 'same_product', label: 'Same product' },
  { id: 'same_domain', label: 'Same domain' },
  { id: 'other_domains', label: 'Other domains' },
  { id: 'all', label: 'All domains' },
]

function fmt(n: number | null | undefined, digits = 3) {
  if (n == null || Number.isNaN(n)) return '—'
  return n.toFixed(digits)
}

export function SimilarPointsPanel({ selected, onFocusNeighbor, onNeighborsChanged }: Props) {
  const [scope, setScope] = useState<SimilarityScope>('all')
  const [k, setK] = useState(8)
  const [data, setData] = useState<SimilarResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [activeRank, setActiveRank] = useState(1)

  useEffect(() => {
    if (!selected) {
      setData(null)
      onNeighborsChanged?.([])
      return
    }
    let cancelled = false
    setLoading(true)
    setError(null)
    fetchSimilarPoints({
      product_id: selected.product_id,
      point_id: selected.point_id,
      scope,
      k,
      include_series: true,
    })
      .then((res) => {
        if (cancelled) return
        setData(res)
        setActiveRank(1)
        onNeighborsChanged?.(res.neighbors)
      })
      .catch((err) => {
        if (cancelled) return
        setError(err instanceof Error ? err.message : String(err))
        setData(null)
        onNeighborsChanged?.([])
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [selected, scope, k]) // eslint-disable-line react-hooks/exhaustive-deps

  if (!selected) {
    return (
      <section className="analysis-block">
        <h3>Similar points</h3>
        <p className="hint">
          Click a measurement point to retrieve nearest embeddings (cosine) from a reusable index —
          not a scan of all 574M rows.
        </p>
      </section>
    )
  }

  const active = data?.neighbors.find((n) => n.rank === activeRank) ?? data?.neighbors[0]
  const qSeries = data?.query.series_preview?.series
  const nSeries = active?.series_preview?.series

  return (
    <section className="analysis-block">
      <h3>Similar points</h3>
      <p className="hint caveat">{data?.caveat}</p>

      <div className="scope-row">
        {SCOPES.map((s) => (
          <button
            key={s.id}
            type="button"
            className={scope === s.id ? 'active' : ''}
            onClick={() => setScope(s.id)}
          >
            {s.label}
          </button>
        ))}
      </div>
      <label className="inline-label">
        Neighbors
        <select value={k} onChange={(e) => setK(Number(e.target.value))}>
          <option value={5}>5</option>
          <option value={8}>8</option>
          <option value={10}>10</option>
        </select>
      </label>

      {loading && <p className="hint">Querying nearest embeddings…</p>}
      {error && <p className="error">{error}</p>}

      {data && (
        <>
          <p className="hint">
            Query cluster {data.query.cluster_id} · unusual distance{' '}
            {fmt(data.query.unusual_distance_to_centroid)} · scope {data.scope}
          </p>
          <ul className="neighbor-list">
            {data.neighbors.map((n) => (
              <li key={`${n.product_id}:${n.point_id}`}>
                <button
                  type="button"
                  className={activeRank === n.rank ? 'active' : ''}
                  onClick={() => {
                    setActiveRank(n.rank)
                    onFocusNeighbor(n)
                  }}
                >
                  <strong>#{n.rank}</strong> cos {fmt(n.cosine_similarity)} · {n.display_domain} ·{' '}
                  {n.product_id.split('::').pop()} · pt {n.point_id}
                  {n.descriptor_distance != null && (
                    <span className="muted"> · desc Δ {fmt(n.descriptor_distance)}</span>
                  )}
                </button>
              </li>
            ))}
          </ul>

          {qSeries && nSeries && (
            <div className="plot-wrap compact">
              <Plot
                data={[
                  {
                    x: qSeries.map((s) => s.date),
                    y: qSeries.map((s) => s.displacement),
                    type: 'scatter',
                    mode: 'lines',
                    name: 'Selected',
                    connectgaps: false,
                    line: { width: 1.6, color: '#1f4e79' },
                  },
                  {
                    x: nSeries.map((s) => s.date),
                    y: nSeries.map((s) => s.displacement),
                    type: 'scatter',
                    mode: 'lines',
                    name: `Neighbor #${active?.rank}`,
                    connectgaps: false,
                    line: { width: 1.4, color: '#c0392b' },
                  },
                ]}
                layout={{
                  autosize: true,
                  margin: { l: 48, r: 12, t: 28, b: 40 },
                  paper_bgcolor: 'rgba(0,0,0,0)',
                  plot_bgcolor: 'rgba(255,255,255,0.55)',
                  title: {
                    text: 'LOS histories (native units; periods may differ)',
                    font: { size: 12 },
                  },
                  legend: { orientation: 'h', y: 1.2 },
                  font: { size: 10 },
                }}
                config={{ displayModeBar: false, responsive: true }}
                style={{ width: '100%', height: '220px' }}
                useResizeHandler
              />
            </div>
          )}

          {active && (
            <dl className="meta-grid tight">
              <div>
                <dt>Neighbor product</dt>
                <dd>{active.product_id}</dd>
              </div>
              <div>
                <dt>Period</dt>
                <dd>
                  {active.date_start || active.series_preview?.first_acquisition} →{' '}
                  {active.date_end || active.series_preview?.last_acquisition}
                </dd>
              </div>
              <div>
                <dt>Unit</dt>
                <dd>
                  {active.series_preview?.native_unit || active.native_unit_default || '—'}
                </dd>
              </div>
              <div>
                <dt>Descriptor Δ</dt>
                <dd>{fmt(active.descriptor_distance ?? null)}</dd>
              </div>
            </dl>
          )}
          {active?.unit_note && <p className="hint">{active.unit_note}</p>}
        </>
      )}
    </section>
  )
}
