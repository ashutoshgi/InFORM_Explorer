/** Static public-demo data client (relative URLs; no localhost / private APIs). */

import type {
  CatalogSummary,
  ProductMeta,
  SimilarResponse,
  TimeSeriesResponse,
} from './api'

function dataUrl(rel: string): string {
  const base = import.meta.env.BASE_URL.endsWith('/')
    ? import.meta.env.BASE_URL
    : `${import.meta.env.BASE_URL}/`
  return `${base}data/${rel.replace(/^\//, '')}`
}

async function getJson<T>(rel: string): Promise<T> {
  const url = dataUrl(rel)
  const res = await fetch(url)
  if (!res.ok) {
    throw new Error(`Demo data missing: ${rel} (${res.status})`)
  }
  return res.json() as Promise<T>
}

export type DemoManifest = {
  mode: string
  capabilities: Record<string, boolean | number>
  limitations: string[]
  attribution: string[]
}

let manifestCache: DemoManifest | null = null

export async function loadDemoManifest(): Promise<DemoManifest> {
  if (manifestCache) return manifestCache
  manifestCache = await getJson<DemoManifest>('manifest.json')
  return manifestCache
}

export function isPublicDemoBuild(): boolean {
  return import.meta.env.VITE_PUBLIC_DEMO === 'true'
}

export async function demoFetchSummary(): Promise<CatalogSummary> {
  return getJson<CatalogSummary>('summary.json')
}

export async function demoFetchCatalog(): Promise<{
  summary: CatalogSummary
  products: ProductMeta[]
}> {
  return getJson('catalog.json')
}

export async function demoFetchGeojson(name: string): Promise<GeoJSON.FeatureCollection> {
  return getJson(name)
}

export function filterFcByCorpus(
  gj: GeoJSON.FeatureCollection,
  corpus_id?: string,
  product_id?: string,
): GeoJSON.FeatureCollection {
  if (!corpus_id && !product_id) return gj
  return {
    type: 'FeatureCollection',
    features: (gj.features || []).filter((f) => {
      const p = f.properties || {}
      if (corpus_id && p.corpus_id !== corpus_id) return false
      if (product_id && p.product_id !== product_id) return false
      return true
    }),
  }
}

export function filterClusterMap(
  gj: GeoJSON.FeatureCollection,
  params: { cluster_id?: number; corpus_id?: string } = {},
): GeoJSON.FeatureCollection {
  return {
    type: 'FeatureCollection',
    features: (gj.features || []).filter((f) => {
      const p = f.properties || {}
      if (params.corpus_id && p.corpus_id !== params.corpus_id) return false
      if (params.cluster_id != null && Number(p.cluster_id) !== params.cluster_id) return false
      return true
    }),
  }
}

export function filterUnusualMap(
  gj: GeoJSON.FeatureCollection,
  params: { corpus_id?: string; min_percentile?: number } = {},
): GeoJSON.FeatureCollection {
  const minP = params.min_percentile ?? 0
  return {
    type: 'FeatureCollection',
    features: (gj.features || []).filter((f) => {
      const p = f.properties || {}
      if (params.corpus_id && p.corpus_id !== params.corpus_id) return false
      const pct = Number(p.unusual_percentile ?? p.percentile ?? 100)
      if (pct < minP) return false
      return true
    }),
  }
}

export async function demoFetchClusters() {
  return getJson<{
    selected_k: number
    selection_rationale?: string
    clusters: Array<{
      cluster_id: number
      label: string
      color: string
      population_in_sample: number
      domain_mix: Record<string, number>
      interpretation_note?: string
    }>
  }>('clusters.json')
}

export async function demoFetchClusterDetail(clusterId: number) {
  const all = await getJson<Record<string, Record<string, unknown>>>('cluster_summaries.json')
  const detail = all[String(clusterId)]
  if (!detail) throw new Error(`Unknown cluster ${clusterId}`)
  return detail
}

export async function demoFetchExplain() {
  return getJson<{
    title: string
    summary: string
    bullets: string[]
    demo_mode?: boolean
  }>('explain.json')
}

export async function demoFetchTimeSeries(
  product_id: string,
  point_id: number,
): Promise<TimeSeriesResponse> {
  const index = await getJson<{ keys: string[]; limitation: string }>('histories_index.json')
  const key = `${product_id}::${point_id}`
  if (!index.keys.includes(key)) {
    throw Object.assign(
      new Error(
        `No displacement history is loaded for ${product_id} point ${point_id} in this hosted build. ${index.limitation} For arbitrary points, run the local Explorer with NetCDF sources.`,
      ),
      { demoLimitation: true },
    )
  }
  const safe = key.replace(/\//g, '_').replace(/:/g, '_')
  const hist = await getJson<Record<string, unknown>>(`histories/${safe}.json`)
  return {
    product_id: String(hist.product_id),
    corpus_id: String(hist.corpus_id),
    display_domain: String(hist.display_domain),
    source_file: '(omitted in public demo — local research build retains NetCDF paths)',
    point_id: Number(hist.point_id),
    longitude: Number(hist.longitude),
    latitude: Number(hist.latitude),
    orientation: String(hist.orientation || 'unknown'),
    native_unit: String(hist.native_unit || ''),
    unit_evidence: String(hist.unit_evidence || ''),
    display_unit: String(hist.native_unit || ''),
    display_scale_from_native: 1,
    reference_mode: 'first_finite',
    n_epochs: Number(hist.n_epochs || 0),
    n_finite: Number(hist.n_finite || 0),
    first_acquisition: (hist.first_acquisition as string) || null,
    last_acquisition: (hist.last_acquisition as string) || null,
    embedding_window: (hist.embedding_window as Record<string, unknown>) || null,
    series: (hist.series as TimeSeriesResponse['series']) || [],
    notes: (hist.notes as string[]) || [],
  }
}

export async function demoFetchSimilar(): Promise<SimilarResponse> {
  throw Object.assign(
    new Error(
      'Nearest-neighbor search is not available in this hosted build. Run the local Explorer with the Float16 archive from Hugging Face (ashutoshgi/inform-global-embeddings_v1).',
    ),
    { demoLimitation: true },
  )
}
