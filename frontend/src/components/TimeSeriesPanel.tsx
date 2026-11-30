import createPlotlyComponent from 'react-plotly.js/factory'
import Plotly from 'plotly.js-dist-min'
import type { SelectedPoint } from './CoverageMap'
import type { EmbeddingPointInfo, TimeSeriesResponse } from '../api'

const Plot = createPlotlyComponent(Plotly as never)

type Props = {
  selected: SelectedPoint | null
  series: TimeSeriesResponse | null
  embeddingInfo: EmbeddingPointInfo | null
  loading: boolean
  error: string | null
  referenceMode: 'raw' | 'first_finite'
  displayUnit: string
  onReferenceMode: (mode: 'raw' | 'first_finite') => void
  onDisplayUnit: (unit: string) => void
  onClose: () => void
}

export function TimeSeriesPanel({
  selected,
  series,
  embeddingInfo,
  loading,
  error,
  referenceMode,
  displayUnit,
  onReferenceMode,
  onDisplayUnit,
  onClose,
}: Props) {
  if (!selected) {
    return (
      <section className="inspector-section empty">
        <h2>Point inspector</h2>
        <p>
          Select a point on the map to view how the ground moved over time.
          Circles mark observations used to calculate its InFORM embedding.
        </p>
      </section>
    )
  }

  const x = series?.series.map((s) => s.date) ?? []
  const y = series?.series.map((s) => s.displacement) ?? []
  const windowMask = series?.series.map((s) => (s.in_embedding_window ? s.displacement : null)) ?? []

  return (
    <section className="inspector-section">
      <header className="inspector-header">
        <div>
          <h2>Point inspector</h2>
          <p className="subtitle">
            {selected.display_domain}
          </p>
        </div>
        <button type="button" className="ghost" onClick={onClose}>
          Close
        </button>
      </header>

      <dl className="meta-grid">
        <div>
          <dt>Coordinates</dt>
          <dd>
            {selected.lon.toFixed(5)}, {selected.lat.toFixed(5)}
          </dd>
        </div>
        {series && (
          <>
            <div>
              <dt>Observations</dt>
              <dd>{series.n_finite.toLocaleString()}</dd>
            </div>
            <div>
              <dt>Period</dt>
              <dd>
                {series.first_acquisition} → {series.last_acquisition}
              </dd>
            </div>
          </>
        )}
      </dl>

      <div className="inspector-controls">
        <label>
          Reference
          <select
            value={referenceMode}
            onChange={(e) => onReferenceMode(e.target.value as 'raw' | 'first_finite')}
          >
            <option value="raw">Original measurements</option>
            <option value="first_finite">Relative to first observation</option>
          </select>
        </label>
        <label>
          Display unit
          <select value={displayUnit} onChange={(e) => onDisplayUnit(e.target.value)}>
            <option value="">Original unit</option>
            <option value="mm">mm</option>
            <option value="cm">cm</option>
          </select>
        </label>
      </div>

      {loading && <p className="hint">Loading time series…</p>}
      {error && <p className="error">{error}</p>}

      {series && (
        <>
          <div className="plot-wrap">
            <Plot
              data={[
                {
                  x,
                  y,
                  type: 'scatter',
                  mode: 'lines+markers',
                  name: 'LOS displacement',
                  connectgaps: false,
                  marker: { size: 5, color: '#1f4e79' },
                  line: { width: 1.5, color: '#1f4e79' },
                },
                {
                  x,
                  y: windowMask,
                  type: 'scatter',
                  mode: 'markers',
                  name: 'Embedding window',
                  marker: { size: 7, color: '#c0392b', symbol: 'circle-open' },
                  connectgaps: false,
                },
              ]}
              layout={{
                autosize: true,
                margin: { l: 55, r: 16, t: 28, b: 48 },
                paper_bgcolor: 'rgba(0,0,0,0)',
                plot_bgcolor: 'rgba(255,255,255,0.55)',
                xaxis: { title: 'Acquisition date', showgrid: true, gridcolor: '#d9e2ec' },
                yaxis: {
                  title: series.display_unit === 'source_unit' ? 'Displacement (unit unverified)' : `Displacement (${series.display_unit})`,
                  showgrid: true,
                  gridcolor: '#d9e2ec',
                  zeroline: true,
                },
                legend: { orientation: 'h', y: 1.15 },
                font: { family: 'IBM Plex Sans, sans-serif', size: 11 },
              }}
              config={{ displayModeBar: false, responsive: true }}
              style={{ width: '100%', height: '280px' }}
              useResizeHandler
            />
          </div>
          {series.display_unit === 'source_unit' && (
            <p className="hint">The measurement unit for this location has not been verified.</p>
          )}
          <p className="hint">
            The red circles indicate observations within the period used to calculate the embedding.
            An embedding is a compact numerical summary of the displacement pattern.
          </p>
        </>
      )}
    </section>
  )
}
