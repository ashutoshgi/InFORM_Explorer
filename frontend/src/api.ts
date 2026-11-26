import {
  demoFetchCatalog,
  demoFetchClusterDetail,
  demoFetchClusters,
  demoFetchExplain,
  demoFetchGeojson,
  demoFetchSimilar,
  demoFetchSummary,
  demoFetchTimeSeries,
  filterClusterMap,
  filterFcByCorpus,
  filterUnusualMap,
  isPublicDemoBuild,
} from './demoClient'

export { isPublicDemoBuild }

export type CorpusInfo = {
  corpus_id: string
  display_domain: string
  color: string
  native_unit_default: string
  unit_evidence: string
  product_count: number
  source_points: number
  arc_inventory_products?: number | null
  exported_embedding_rows: number | null
  embedding_products_complete: number | null
}

export type CountBreakdown = {
  arc_inventory_products: number | null
  arc_eligible_measurement_points: number | null
  local_catalog_products: number
  local_source_points: number
  local_products_on_disk: number
  map_sample_points: number
  embedding_products_complete: number | null
  embedding_rows_total: number | null
  embedding_archive_products?: number | null
  embedding_archive_rows?: number | null
  embedding_status: string
  embedding_audit_snapshot: {
    as_of?: string
    completed_products?: number
    exported_rows?: number
    note?: string
  } | null
  product_count_delta_local_minus_arc: number | null
  corpus_count_differences: string[]
}

export type ProductMeta = {
  product_id: string
  corpus_id: string
  display_domain: string
  dataset: string
  display_name?: string | null
  group_id?: string | null
  group_label?: string | null
  place_name?: string | null
  shard_index?: number | null
  shard_count?: number | null
  source_id?: string | null
  source_file?: string | null
  source_exists?: boolean
  n_points: number
  n_epochs: number | null
  center_lon: number
  center_lat: number
  min_lon?: number
  max_lon?: number
  min_lat?: number
  max_lat?: number
  first_acquisition?: string | null
  last_acquisition?: string | null
  native_unit?: string | null
  unit_evidence?: string | null
  embedding_status: string
  exported_rows?: number | null
  embedding_source_product?: string | null
  date_start?: string | null
  date_end?: string | null
  color?: string | null
}

export type CatalogSummary = {
  generated_at: string
  data_root: string | null
  embeddings_root: string | null
  footprints_source: string
  total_products: number
  total_source_points: number
  products_with_source_file: number
  embedding_products_complete: number
  embedding_rows_total: number | null
  counts?: CountBreakdown | null
  corpora: CorpusInfo[]
  notes: string[]
  demo_mode?: boolean
}

export type TimeSeriesResponse = {
  product_id: string
  corpus_id: string
  display_domain: string
  source_file: string
  point_id: number
  longitude: number
  latitude: number
  orientation: string
  native_unit: string
  unit_evidence: string
  display_unit: string
  display_scale_from_native: number
  reference_mode: 'raw' | 'first_finite'
  n_epochs: number
  n_finite: number
  first_acquisition: string | null
  last_acquisition: string | null
  embedding_window: Record<string, unknown> | null
  series: Array<{
    date: string
    days_since_epoch: number
    displacement: number | null
    in_embedding_window: boolean
  }>
  notes: string[]
}

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url)
  if (!res.ok) {
    const detail = await res.text()
    throw new Error(detail || res.statusText)
  }
  return res.json() as Promise<T>
}

export function fetchSummary() {
  if (isPublicDemoBuild()) return demoFetchSummary()
  return getJson<CatalogSummary>('/api/summary')
}

export function fetchCatalog(params: { corpus_id?: string; q?: string } = {}) {
  if (isPublicDemoBuild()) {
    return demoFetchCatalog().then((cat) => {
      let products = cat.products
      if (params.corpus_id) {
        products = products.filter((p) => p.corpus_id === params.corpus_id)
      }
      if (params.q) {
        const q = params.q.toLowerCase()
        products = products.filter(
          (p) =>
            (p.display_name || '').toLowerCase().includes(q) ||
            (p.group_label || '').toLowerCase().includes(q) ||
            p.dataset.toLowerCase().includes(q) ||
            p.product_id.toLowerCase().includes(q) ||
            p.display_domain.toLowerCase().includes(q),
        )
      }
      return { summary: cat.summary, products }
    })
  }
  const qs = new URLSearchParams()
  if (params.corpus_id) qs.set('corpus_id', params.corpus_id)
  if (params.q) qs.set('q', params.q)
  const suffix = qs.toString() ? `?${qs}` : ''
  return getJson<{ summary: CatalogSummary; products: ProductMeta[] }>(`/api/catalog${suffix}`)
}

export function fetchFootprints(corpus_id?: string) {
  if (isPublicDemoBuild()) {
    return demoFetchGeojson('training_footprints.geojson').then((gj) =>
      filterFcByCorpus(gj, corpus_id),
    )
  }
  const qs = corpus_id ? `?corpus_id=${encodeURIComponent(corpus_id)}` : ''
  return getJson<GeoJSON.FeatureCollection>(`/api/coverage/footprints${qs}`)
}

export function fetchCenters(corpus_id?: string) {
  if (isPublicDemoBuild()) {
    return demoFetchGeojson('product_centers.geojson').then((gj) =>
      filterFcByCorpus(gj, corpus_id),
    )
  }
  const qs = corpus_id ? `?corpus_id=${encodeURIComponent(corpus_id)}` : ''
  return getJson<GeoJSON.FeatureCollection>(`/api/coverage/centers${qs}`)
}

export function fetchDomains(corpus_id?: string) {
  if (isPublicDemoBuild()) {
    return demoFetchGeojson('domain_aggregates.geojson').then((gj) =>
      filterFcByCorpus(gj, corpus_id),
    )
  }
  const qs = corpus_id ? `?corpus_id=${encodeURIComponent(corpus_id)}` : ''
  return getJson<GeoJSON.FeatureCollection>(`/api/coverage/domains${qs}`)
}

export function fetchSamplePoints(params: { corpus_id?: string; product_id?: string } = {}) {
  if (isPublicDemoBuild()) {
    return demoFetchGeojson('sample_points.geojson').then((gj) =>
      filterFcByCorpus(gj, params.corpus_id, params.product_id),
    )
  }
  const qs = new URLSearchParams()
  if (params.corpus_id) qs.set('corpus_id', params.corpus_id)
  if (params.product_id) qs.set('product_id', params.product_id)
  const suffix = qs.toString() ? `?${qs}` : ''
  return getJson<GeoJSON.FeatureCollection>(`/api/coverage/points${suffix}`)
}

export function fetchTimeSeries(params: {
  product_id: string
  point_id: number
  reference_mode?: 'raw' | 'first_finite'
  display_unit?: string
}) {
  if (isPublicDemoBuild()) {
    return demoFetchTimeSeries(params.product_id, params.point_id)
  }
  const qs = new URLSearchParams({
    product_id: params.product_id,
    point_id: String(params.point_id),
  })
  if (params.reference_mode) qs.set('reference_mode', params.reference_mode)
  if (params.display_unit) qs.set('display_unit', params.display_unit)
  return getJson<TimeSeriesResponse>(`/api/timeseries?${qs}`)
}

export function fetchEmbeddingsStatus() {
  if (isPublicDemoBuild()) {
    return Promise.resolve({
      status: 'public_demo',
      live_hdf5: false,
      note: 'Float16 archive is not shipped in the public demo.',
    })
  }
  return getJson<Record<string, unknown>>('/api/embeddings/status')
}

export function fetchEmbeddingReconcile() {
  if (isPublicDemoBuild()) {
    return Promise.resolve({ status: 'public_demo', live_reconcile: false })
  }
  return getJson<Record<string, unknown>>('/api/embeddings/reconcile')
}

export function fetchEmbeddingGrid(resolution: '1deg' | '0p25deg' = '1deg') {
  if (isPublicDemoBuild()) {
    // Only the 1° pack is shipped; finer grid stays local-only.
    return demoFetchGeojson('embedding_grid_1deg.geojson')
  }
  return getJson<GeoJSON.FeatureCollection>(
    `/api/embeddings/grid?resolution=${encodeURIComponent(resolution)}`,
  )
}

export function fetchEmbeddingProductMeans(corpus_id?: string) {
  if (isPublicDemoBuild()) {
    return demoFetchGeojson('embedding_product_pca.geojson').then((gj) =>
      filterFcByCorpus(gj, corpus_id),
    )
  }
  const qs = corpus_id ? `?corpus_id=${encodeURIComponent(corpus_id)}` : ''
  return getJson<GeoJSON.FeatureCollection>(`/api/embeddings/product-means${qs}`)
}

export function fetchEmbeddingSamples(params: {
  west: number
  south: number
  east: number
  north: number
  product_id?: string
  corpus_id?: string
  limit?: number
}) {
  if (isPublicDemoBuild()) {
    // Live HDF5 viewport sampling requires the research build.
    return Promise.resolve({
      type: 'FeatureCollection' as const,
      features: [],
      meta: {
        public_demo: true,
        note: 'Viewport embedding samples require the local Float16 archive.',
      },
    })
  }
  const qs = new URLSearchParams({
    west: String(params.west),
    south: String(params.south),
    east: String(params.east),
    north: String(params.north),
  })
  if (params.product_id) qs.set('product_id', params.product_id)
  if (params.corpus_id) qs.set('corpus_id', params.corpus_id)
  if (params.limit != null) qs.set('limit', String(params.limit))
  return getJson<GeoJSON.FeatureCollection & { meta?: Record<string, unknown> }>(
    `/api/embeddings/samples?${qs}`,
  )
}

export type EmbeddingPointInfo = {
  product_id?: string
  point_id: number
  longitude: number
  latitude: number
  valid_fraction?: number
  date_start?: string | null
  date_end?: string | null
  source_product?: string | null
  pca?: { pc1: number; pc2: number; pc3: number }
  pca_color?: string
  pca_rgb?: number[]
  pca_explained_variance_ratio?: number[]
  embedding_dim?: number
  embedding_dtype?: string
  has_embedding?: boolean
}

export function fetchEmbeddingPoint(product_id: string, point_id: number) {
  if (isPublicDemoBuild()) {
    return Promise.resolve({
      product_id,
      point_id,
      longitude: NaN,
      latitude: NaN,
      has_embedding: false,
      source_product: null,
    } satisfies EmbeddingPointInfo)
  }
  const qs = new URLSearchParams({
    product_id,
    point_id: String(point_id),
  })
  return getJson<EmbeddingPointInfo>(`/api/embeddings/point?${qs}`)
}

export type SimilarityScope = 'same_product' | 'same_domain' | 'other_domains' | 'all'

export type SeriesPreview = {
  native_unit?: string
  n_epochs?: number
  n_finite?: number
  first_acquisition?: string | null
  last_acquisition?: string | null
  series?: Array<{
    date: string
    days_since_epoch: number
    displacement: number | null
    in_embedding_window?: boolean
  }>
}

export type SimilarNeighbor = {
  rank: number
  product_id: string
  corpus_id?: string
  display_domain?: string
  point_id: number
  lon: number
  lat: number
  cosine_similarity: number
  cluster_id?: number | null
  date_start?: string | null
  date_end?: string | null
  native_unit_default?: string | null
  source_product?: string | null
  descriptors?: Record<string, unknown>
  descriptor_distance?: number | null
  unit_note?: string
  series_preview?: SeriesPreview
  series_error?: string
}

export type SimilarResponse = {
  query: {
    product_id: string
    point_id: number
    corpus_id?: string | null
    longitude?: number
    latitude?: number
    cluster_id?: number
    unusual_distance_to_centroid?: number
    descriptors?: Record<string, unknown>
    date_start?: string | null
    date_end?: string | null
    series_preview?: SeriesPreview | null
  }
  scope: SimilarityScope
  k: number
  neighbors: SimilarNeighbor[]
  caveat: string
  index?: Record<string, unknown>
}

export function fetchSimilarPoints(params: {
  product_id: string
  point_id: number
  scope?: SimilarityScope
  k?: number
  include_series?: boolean
}) {
  if (isPublicDemoBuild()) return demoFetchSimilar()
  const qs = new URLSearchParams({
    product_id: params.product_id,
    point_id: String(params.point_id),
  })
  if (params.scope) qs.set('scope', params.scope)
  if (params.k != null) qs.set('k', String(params.k))
  if (params.include_series != null) qs.set('include_series', String(params.include_series))
  return getJson<SimilarResponse>(`/api/analysis/similar?${qs}`)
}

export function fetchAnalysisStatus() {
  if (isPublicDemoBuild()) {
    return Promise.resolve({
      status: 'public_demo',
      live_similar: false,
      live_hdf5: false,
    })
  }
  return getJson<Record<string, unknown>>('/api/analysis/status')
}

export function fetchClusters() {
  if (isPublicDemoBuild()) return demoFetchClusters()
  return getJson<{
    selected_k: number
    selection_rationale?: string
    kmeans_candidates?: unknown
    clusters: Array<{
      cluster_id: number
      label: string
      color: string
      population_in_sample: number
      domain_mix: Record<string, number>
      interpretation_note?: string
    }>
  }>('/api/analysis/clusters')
}

export function fetchClusterDetail(clusterId: number) {
  if (isPublicDemoBuild()) return demoFetchClusterDetail(clusterId)
  return getJson<Record<string, unknown>>(`/api/analysis/clusters/${clusterId}`)
}

export function fetchClusterMap(params: { cluster_id?: number; corpus_id?: string } = {}) {
  if (isPublicDemoBuild()) {
    return demoFetchGeojson('cluster_map.geojson').then((gj) => filterClusterMap(gj, params))
  }
  const qs = new URLSearchParams()
  if (params.cluster_id != null) qs.set('cluster_id', String(params.cluster_id))
  if (params.corpus_id) qs.set('corpus_id', params.corpus_id)
  const suffix = qs.toString() ? `?${qs}` : ''
  return getJson<GeoJSON.FeatureCollection>(`/api/analysis/cluster-map${suffix}`)
}

export function fetchUnusualMap(params: { corpus_id?: string; min_percentile?: number } = {}) {
  if (isPublicDemoBuild()) {
    return demoFetchGeojson('unusual_map.geojson').then((gj) => filterUnusualMap(gj, params))
  }
  const qs = new URLSearchParams()
  if (params.corpus_id) qs.set('corpus_id', params.corpus_id)
  if (params.min_percentile != null) qs.set('min_percentile', String(params.min_percentile))
  return getJson<GeoJSON.FeatureCollection & { meta?: Record<string, unknown> }>(
    `/api/analysis/unusual-map?${qs}`,
  )
}

export function fetchExplain() {
  if (isPublicDemoBuild()) return demoFetchExplain()
  return getJson<{
    title: string
    summary: string
    bullets: string[]
    analysis?: Record<string, unknown>
    worked_example_hint?: string
  }>('/api/analysis/explain')
}
