import { useEffect, useState } from 'react'
import createPlotlyComponent from 'react-plotly.js/factory'
import Plotly from 'plotly.js-dist-min'
import { fetchClusterDetail, fetchClusters, fetchExplain } from '../api'

const Plot = createPlotlyComponent(Plotly as never)

type Props = {
  selectedClusterId: number | null
  onSelectCluster: (id: number | null) => void
}

export function ClusterPanel({ selectedClusterId, onSelectCluster }: Props) {
  const [clusters, setClusters] = useState<
    Array<{
      cluster_id: number
      label: string
      color: string
      population_in_sample: number
      domain_mix: Record<string, number>
      interpretation_note?: string
    }>
  >([])
  const [detail, setDetail] = useState<Record<string, unknown> | null>(null)
  const [explain, setExplain] = useState<{
    title: string
    summary: string
    bullets: string[]
  } | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    fetchClusters()
      .then((res) => {
        setClusters(res.clusters)
      })
      .catch((err) => setError(err instanceof Error ? err.message : String(err)))
    fetchExplain()
      .then((e) => setExplain({ title: e.title, summary: e.summary, bullets: e.bullets }))
      .catch(() => undefined)
  }, [])

  useEffect(() => {
    if (selectedClusterId == null) {
      setDetail(null)
      return
    }
    let cancelled = false
    fetchClusterDetail(selectedClusterId)
      .then((d) => {
        if (!cancelled) setDetail(d)
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : String(err))
      })
    return () => {
      cancelled = true
    }
  }, [selectedClusterId])

  const reps = (detail?.representatives as Array<Record<string, unknown>>) || []

  return (
    <section className="analysis-block">
      <h3>Embedding clusters</h3>
      {error && <p className="error">{error}</p>}
      <p className="hint">
        Each color represents a group of similar learned displacement patterns.
        The groups are not labels for specific hazards.
      </p>

      <ul className="cluster-list">
        {clusters.map((c) => (
          <li key={c.cluster_id}>
            <button
              type="button"
              className={selectedClusterId === c.cluster_id ? 'active' : ''}
              onClick={() =>
                onSelectCluster(selectedClusterId === c.cluster_id ? null : c.cluster_id)
              }
            >
              <span className="swatch" style={{ background: c.color }} />
              Group {c.cluster_id + 1} · {c.population_in_sample.toLocaleString()} locations
            </button>
          </li>
        ))}
      </ul>

      {detail && (
        <div className="cluster-detail">
          <p className="hint">Examples of displacement histories from this group.</p>
          {reps.slice(0, 4).map((rep, i) => {
            const series = (rep.series as Array<{ date: string; displacement: number | null }>) || []
            return (
              <div key={`${rep.product_id}:${rep.point_id}`} className="rep-card">
                <p className="hint">
                  Example {i + 1} · {String(rep.display_domain)}
                </p>
                {series.length > 0 && (
                  <Plot
                    data={[
                      {
                        x: series.map((s) => s.date),
                        y: series.map((s) => s.displacement),
                        type: 'scatter',
                        mode: 'lines',
                        connectgaps: false,
                        line: { width: 1.2, color: String(detail.color || '#1f4e79') },
                        showlegend: false,
                      },
                    ]}
                    layout={{
                      autosize: true,
                      height: 120,
                      margin: { l: 36, r: 8, t: 8, b: 28 },
                      paper_bgcolor: 'rgba(0,0,0,0)',
                      plot_bgcolor: 'rgba(255,255,255,0.5)',
                      font: { size: 9 },
                    }}
                    config={{ displayModeBar: false, responsive: true }}
                    style={{ width: '100%', height: '120px' }}
                    useResizeHandler
                  />
                )}
              </div>
            )
          })}
        </div>
      )}

      {explain && (
        <div className="explain-panel">
          <h3>{explain.title}</h3>
          <p>
            An embedding is a compact numerical description of a displacement history.
            InFORM compares these learned descriptions to highlight similar patterns,
            including patterns observed in different geographic regions.
          </p>
          <p>Patterns can be compared across regions, but similar embeddings do not necessarily indicate the same deformation mechanism.</p>
        </div>
      )}
    </section>
  )
}
