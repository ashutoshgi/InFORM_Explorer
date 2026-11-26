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
          Click a sampled map point to inspect its LOS displacement history. Missing observations
          remain gaps (no interpolation). When a history is not available in this build, the
          inspector explains that clearly rather than inventing values.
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
            {selected.display_domain} · point {selected.point_id}
          </p>
        </div>
        <button type="button" className="ghost" onClick={onClose}>
          Close
        </button>
      </header>

      <dl className="meta-grid">
        <div>
          <dt>Source ID</dt>
          <dd title={selected.product_id}>{selected.product_id}</dd>
        </div>
        <div>
          <dt>Coordinates</dt>
          <dd>
            {selected.lon.toFixed(5)}, {selected.lat.toFixed(5)}
          </dd>
        </div>
        {series && (
          <>
            <div>
              <dt>Orientation</dt>
              <dd>{series.orientation}</dd>
            </div>
            <div>
              <dt>Finite / epochs</dt>
              <dd>
                {series.n_finite} / {series.n_epochs}
              </dd>
            </div>
            <div>
              <dt>Native unit</dt>
              <dd>{series.native_unit}</dd>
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
            <option value="raw">Raw source history</option>
            <option value="first_finite">Referenced to first finite</option>
          </select>
        </label>
        <label>
          Display unit
          <select value={displayUnit} onChange={(e) => onDisplayUnit(e.target.value)}>
            <option value="">Native</option>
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
                title: {
                  text: `LOS displacement (${series.display_unit})`,
                  font: { size: 13, family: 'IBM Plex Sans, sans-serif' },
                },
                xaxis: { title: 'Acquisition date', showgrid: true, gridcolor: '#d9e2ec' },
                yaxis: {
                  title: series.display_unit,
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
          <p className="unit-evidence">{series.unit_evidence}</p>
          {series.notes.map((n) => (
            <p key={n} className="hint">
              {n}
            </p>
          ))}
          {series.embedding_window ? (
            <p className="hint">
              Embedding window: {String(series.embedding_window.date_start)} →{' '}
              {String(series.embedding_window.date_end)}
            </p>
          ) : embeddingInfo?.date_start ? (
            <p className="hint">
              Embedding window: {embeddingInfo.date_start} → {embeddingInfo.date_end}
            </p>
          ) : (
            <p className="hint">Embedding window metadata unavailable for this point.</p>
          )}
          {embeddingInfo?.pca && (
            <div className="embedding-pca">
              <p className="hint">
                Global PCA: PC1={embeddingInfo.pca.pc1.toFixed(3)}, PC2=
                {embeddingInfo.pca.pc2.toFixed(3)}, PC3={embeddingInfo.pca.pc3.toFixed(3)}
                {embeddingInfo.pca_color ? (
                  <>
                    {' '}
                    <span
                      className="swatch inline"
                      style={{ background: embeddingInfo.pca_color, display: 'inline-block' }}
                    />
                  </>
                ) : null}
              </p>
              {embeddingInfo.pca_explained_variance_ratio && (
                <p className="hint">
                  Explained variance ratio:{' '}
                  {embeddingInfo.pca_explained_variance_ratio
                    .map((v) => `${(v * 100).toFixed(1)}%`)
                    .join(' / ')}
                </p>
              )}
              {embeddingInfo.source_product && (
                <p className="hint">Embedding source: {embeddingInfo.source_product}</p>
              )}
            </div>
          )}
          <p className="source-path" title={series.source_file}>
            Source: {series.source_file}
          </p>
        </>
      )}
    </section>
  )
}
