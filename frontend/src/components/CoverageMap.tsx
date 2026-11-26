import { useEffect, useRef, useState, type MutableRefObject } from 'react'
import maplibregl, {
  type GeoJSONSource,
  type LngLatBoundsLike,
  type Map as MapLibreMap,
  type MapLayerMouseEvent,
} from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'
import type { CorpusInfo } from '../api'

export type SelectedPoint = {
  product_id: string
  point_id: number
  corpus_id: string
  display_domain: string
  lon: number
  lat: number
  native_unit?: string
}

export type BasemapMode = 'light' | 'dark'
export type OverlayMode = 'coverage' | 'clusters' | 'unusual' | 'pca'

type Props = {
  footprints: GeoJSON.FeatureCollection | null
  centers: GeoJSON.FeatureCollection | null
  domains: GeoJSON.FeatureCollection | null
  points: GeoJSON.FeatureCollection | null
  embGrid: GeoJSON.FeatureCollection | null
  embMeans: GeoJSON.FeatureCollection | null
  embSamples: GeoJSON.FeatureCollection | null
  clusterPoints: GeoJSON.FeatureCollection | null
  unusualPoints: GeoJSON.FeatureCollection | null
  neighborPoints?: GeoJSON.FeatureCollection | null
  corpora: CorpusInfo[]
  basemap: BasemapMode
  onBasemapChange: (mode: BasemapMode) => void
  overlayMode: OverlayMode
  onOverlayModeChange: (mode: OverlayMode) => void
  onSelectPoint: (point: SelectedPoint) => void
  onViewportIdle?: (bbox: [number, number, number, number], zoom: number) => void
  focus?: { lon: number; lat: number; bounds?: [number, number, number, number] } | null
}

const STYLE_URLS: Record<BasemapMode, string> = {
  light: 'https://tiles.openfreemap.org/styles/liberty',
  dark: 'https://tiles.openfreemap.org/styles/dark',
}

/** Zoom thresholds for progressive disclosure */
const Z_FOOTPRINT_MIN = 3.0
const Z_POINTS_MIN = 6.0

function setGeoJson(map: MapLibreMap, sourceId: string, data: GeoJSON.FeatureCollection) {
  const src = map.getSource(sourceId) as GeoJSONSource | undefined
  if (src) src.setData(data)
}

type HandlerBag = {
  enter: () => void
  leave: () => void
  click: (e: MapLayerMouseEvent) => void
}

function ensureOverlayLayers(
  map: MapLibreMap,
  onSelectRef: MutableRefObject<(p: SelectedPoint) => void>,
) {
  const prev = (map as unknown as { __informHandlers?: HandlerBag }).__informHandlers
  if (prev) {
    for (const layer of [
      'sample-points-circle',
      'emb-samples-circle',
      'cluster-points-circle',
      'unusual-points-circle',
      'neighbor-points-circle',
    ]) {
      map.off('mouseenter', layer, prev.enter)
      map.off('mouseleave', layer, prev.leave)
      map.off('click', layer, prev.click)
    }
  }

  if (!map.getSource('domains')) {
    map.addSource('domains', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } })
    // Domain envelopes kept for optional filter context but nearly transparent —
    // global view is carried by heatmap + product centers (not bbox rectangles).
    map.addLayer({
      id: 'domains-fill',
      type: 'fill',
      source: 'domains',
      maxzoom: 2.2,
      paint: {
        'fill-color': ['coalesce', ['get', 'color'], '#4a6fa5'],
        'fill-opacity': 0.04,
      },
    })
    map.addLayer({
      id: 'domains-line',
      type: 'line',
      source: 'domains',
      maxzoom: 2.2,
      paint: {
        'line-color': ['coalesce', ['get', 'color'], '#1b2a3a'],
        'line-width': 0.6,
        'line-opacity': 0.15,
      },
    })
  }

  if (!map.getSource('centers')) {
    map.addSource('centers', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } })
    map.addLayer({
      id: 'centers-heat',
      type: 'heatmap',
      source: 'centers',
      maxzoom: Z_FOOTPRINT_MIN + 0.8,
      paint: {
        'heatmap-weight': [
          'interpolate', ['linear'], ['get', 'n_points'],
          0, 0.2,
          5_000_000, 1,
        ],
        'heatmap-intensity': [
          'interpolate', ['linear'], ['zoom'],
          0, 0.5,
          3, 1.1,
        ],
        'heatmap-radius': [
          'interpolate', ['linear'], ['zoom'],
          0, 8,
          3, 18,
        ],
        'heatmap-opacity': [
          'interpolate', ['linear'], ['zoom'],
          0, 0.85,
          Z_FOOTPRINT_MIN, 0.35,
          Z_FOOTPRINT_MIN + 0.8, 0,
        ],
        'heatmap-color': [
          'interpolate', ['linear'], ['heatmap-density'],
          0, 'rgba(0,0,0,0)',
          0.15, 'rgba(43,108,176,0.25)',
          0.4, 'rgba(49,151,149,0.45)',
          0.65, 'rgba(107,70,193,0.6)',
          0.85, 'rgba(197,48,48,0.7)',
          1, 'rgba(183,121,31,0.85)',
        ],
      },
    })
    map.addLayer({
      id: 'centers-circle',
      type: 'circle',
      source: 'centers',
      maxzoom: Z_FOOTPRINT_MIN + 0.5,
      paint: {
        'circle-radius': [
          'interpolate', ['linear'], ['zoom'],
          0, 2.4,
          3, 5,
        ],
        'circle-color': ['coalesce', ['get', 'color'], '#2b6cb0'],
        'circle-opacity': 0.9,
        'circle-stroke-width': 0.7,
        'circle-stroke-color': '#ffffff',
      },
    })
  }

  if (!map.getSource('footprints')) {
    map.addSource('footprints', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } })
    map.addLayer({
      id: 'footprints-fill',
      type: 'fill',
      source: 'footprints',
      minzoom: Z_FOOTPRINT_MIN,
      paint: {
        'fill-color': ['coalesce', ['get', 'color'], '#4a6fa5'],
        'fill-opacity': [
          'interpolate', ['linear'], ['zoom'],
          Z_FOOTPRINT_MIN, 0.12,
          5, 0.18,
          8, 0.22,
        ],
      },
    })
    map.addLayer({
      id: 'footprints-line',
      type: 'line',
      source: 'footprints',
      minzoom: Z_FOOTPRINT_MIN,
      paint: {
        'line-color': ['coalesce', ['get', 'color'], '#1b2a3a'],
        'line-width': [
          'interpolate', ['linear'], ['zoom'],
          Z_FOOTPRINT_MIN, 0.7,
          8, 1.4,
        ],
        'line-opacity': 0.75,
      },
    })
  }

  if (!map.getSource('sample-points')) {
    map.addSource('sample-points', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } })
    map.addLayer({
      id: 'sample-points-circle',
      type: 'circle',
      source: 'sample-points',
      minzoom: Z_POINTS_MIN,
      paint: {
        'circle-radius': [
          'interpolate', ['linear'], ['zoom'],
          Z_POINTS_MIN, 3.2,
          9, 5.5,
          12, 7.5,
        ],
        'circle-color': ['coalesce', ['get', 'color'], '#c53030'],
        'circle-stroke-width': 1,
        'circle-stroke-color': '#111827',
        'circle-opacity': 0.92,
      },
    })
  }

  if (!map.getSource('emb-grid')) {
    map.addSource('emb-grid', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } })
    map.addLayer({
      id: 'emb-grid-fill',
      type: 'fill',
      source: 'emb-grid',
      maxzoom: Z_FOOTPRINT_MIN + 0.6,
      paint: {
        'fill-color': ['coalesce', ['get', 'pca_color'], '#888888'],
        'fill-opacity': 0.55,
      },
    })
    map.addLayer({
      id: 'emb-grid-line',
      type: 'line',
      source: 'emb-grid',
      maxzoom: Z_FOOTPRINT_MIN + 0.6,
      paint: {
        'line-color': '#1a202c',
        'line-width': 0.3,
        'line-opacity': 0.25,
      },
    })
  }

  if (!map.getSource('emb-means')) {
    map.addSource('emb-means', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } })
    map.addLayer({
      id: 'emb-means-circle',
      type: 'circle',
      source: 'emb-means',
      minzoom: 2.5,
      maxzoom: Z_POINTS_MIN + 0.2,
      paint: {
        'circle-radius': [
          'interpolate', ['linear'], ['zoom'],
          2.5, 3,
          5, 6,
        ],
        'circle-color': ['coalesce', ['get', 'pca_color'], '#888888'],
        'circle-opacity': 0.9,
        'circle-stroke-width': 0.8,
        'circle-stroke-color': '#ffffff',
      },
    })
  }

  if (!map.getSource('emb-samples')) {
    map.addSource('emb-samples', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } })
    map.addLayer({
      id: 'emb-samples-circle',
      type: 'circle',
      source: 'emb-samples',
      minzoom: Z_POINTS_MIN - 0.5,
      paint: {
        'circle-radius': [
          'interpolate', ['linear'], ['zoom'],
          5.5, 3.4,
          9, 6,
        ],
        'circle-color': ['coalesce', ['get', 'pca_color'], '#888888'],
        'circle-stroke-width': 1,
        'circle-stroke-color': '#111827',
        'circle-opacity': 0.92,
      },
    })
  }

  if (!map.getSource('cluster-points')) {
    map.addSource('cluster-points', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } })
    map.addLayer({
      id: 'cluster-points-circle',
      type: 'circle',
      source: 'cluster-points',
      paint: {
        'circle-radius': [
          'interpolate', ['linear'], ['zoom'],
          1, 2.2,
          5, 4.5,
          8, 6,
        ],
        'circle-color': ['coalesce', ['get', 'cluster_color'], '#888888'],
        'circle-opacity': 0.88,
        'circle-stroke-width': 0.6,
        'circle-stroke-color': '#ffffff',
      },
    })
  }

  if (!map.getSource('unusual-points')) {
    map.addSource('unusual-points', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } })
    map.addLayer({
      id: 'unusual-points-circle',
      type: 'circle',
      source: 'unusual-points',
      paint: {
        'circle-radius': [
          'interpolate', ['linear'], ['get', 'unusual_percentile'],
          90, 3.5,
          99, 7,
        ],
        'circle-color': '#b7791f',
        'circle-opacity': 0.9,
        'circle-stroke-width': 1,
        'circle-stroke-color': '#1a202c',
      },
    })
  }

  if (!map.getSource('neighbor-points')) {
    map.addSource('neighbor-points', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } })
    map.addLayer({
      id: 'neighbor-points-circle',
      type: 'circle',
      source: 'neighbor-points',
      paint: {
        'circle-radius': 7,
        'circle-color': '#c53030',
        'circle-opacity': 0.95,
        'circle-stroke-width': 2,
        'circle-stroke-color': '#ffffff',
      },
    })
  }

  const handlers: HandlerBag = {
    enter: () => {
      map.getCanvas().style.cursor = 'pointer'
    },
    leave: () => {
      map.getCanvas().style.cursor = ''
    },
    click: (e) => {
      const f = e.features?.[0]
      if (!f || f.geometry.type !== 'Point') return
      const props = f.properties || {}
      const coords = (f.geometry as GeoJSON.Point).coordinates
      onSelectRef.current({
        product_id: String(props.product_id),
        point_id: Number(props.point_id),
        corpus_id: String(props.corpus_id),
        display_domain: String(props.display_domain || props.corpus_id || ''),
        lon: coords[0],
        lat: coords[1],
        native_unit: props.native_unit ? String(props.native_unit) : undefined,
      })
    },
  }
  map.off('mouseenter', 'sample-points-circle', handlers.enter)
  map.off('mouseleave', 'sample-points-circle', handlers.leave)
  map.off('click', 'sample-points-circle', handlers.click)
  map.off('mouseenter', 'emb-samples-circle', handlers.enter)
  map.off('mouseleave', 'emb-samples-circle', handlers.leave)
  map.off('click', 'emb-samples-circle', handlers.click)
  map.on('mouseenter', 'sample-points-circle', handlers.enter)
  map.on('mouseleave', 'sample-points-circle', handlers.leave)
  map.on('click', 'sample-points-circle', handlers.click)
  map.on('mouseenter', 'emb-samples-circle', handlers.enter)
  map.on('mouseleave', 'emb-samples-circle', handlers.leave)
  map.on('click', 'emb-samples-circle', handlers.click)
  for (const layer of ['cluster-points-circle', 'unusual-points-circle', 'neighbor-points-circle']) {
    map.on('mouseenter', layer, handlers.enter)
    map.on('mouseleave', layer, handlers.leave)
    map.on('click', layer, handlers.click)
  }
  ;(map as unknown as { __informHandlers?: HandlerBag }).__informHandlers = handlers

  // Keep InFORM overlays above OpenFreeMap basemap/label stacks.
  for (const id of [
    'domains-fill',
    'domains-line',
    'centers-heat',
    'centers-circle',
    'footprints-fill',
    'footprints-line',
    'sample-points-circle',
    'emb-grid-fill',
    'emb-grid-line',
    'emb-means-circle',
    'emb-samples-circle',
    'cluster-points-circle',
    'unusual-points-circle',
    'neighbor-points-circle',
  ]) {
    if (map.getLayer(id)) map.moveLayer(id)
  }
}

export function CoverageMap({
  footprints,
  centers,
  domains,
  points,
  embGrid,
  embMeans,
  embSamples,
  clusterPoints,
  unusualPoints,
  neighborPoints,
  corpora,
  basemap,
  onBasemapChange,
  overlayMode,
  onOverlayModeChange,
  onSelectPoint,
  onViewportIdle,
  focus,
}: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const mapRef = useRef<MapLibreMap | null>(null)
  const onSelectRef = useRef(onSelectPoint)
  const onViewportIdleRef = useRef(onViewportIdle)
  const basemapInitRef = useRef(true)
  const dataRef = useRef({
    footprints,
    centers,
    domains,
    points,
    embGrid,
    embMeans,
    embSamples,
    clusterPoints,
    unusualPoints,
    neighborPoints,
  })
  dataRef.current = {
    footprints,
    centers,
    domains,
    points,
    embGrid,
    embMeans,
    embSamples,
    clusterPoints,
    unusualPoints,
    neighborPoints,
  }
  const [ready, setReady] = useState(false)
  const [basemapError, setBasemapError] = useState<string | null>(null)
  const [zoom, setZoom] = useState(1.6)
  onSelectRef.current = onSelectPoint
  onViewportIdleRef.current = onViewportIdle

  const applyAllData = (map: MapLibreMap) => {
    const d = dataRef.current
    if (d.domains) setGeoJson(map, 'domains', d.domains)
    if (d.centers) setGeoJson(map, 'centers', d.centers)
    if (d.footprints) setGeoJson(map, 'footprints', d.footprints)
    if (d.points) setGeoJson(map, 'sample-points', d.points)
    if (d.embGrid) setGeoJson(map, 'emb-grid', d.embGrid)
    if (d.embMeans) setGeoJson(map, 'emb-means', d.embMeans)
    if (d.embSamples) setGeoJson(map, 'emb-samples', d.embSamples)
    if (d.clusterPoints) setGeoJson(map, 'cluster-points', d.clusterPoints)
    if (d.unusualPoints) setGeoJson(map, 'unusual-points', d.unusualPoints)
    if (d.neighborPoints) setGeoJson(map, 'neighbor-points', d.neighborPoints)
  }

  const applyOverlayVisibility = (map: MapLibreMap, mode: OverlayMode) => {
    const setVis = (ids: string[], vis: 'visible' | 'none') => {
      for (const id of ids) {
        if (map.getLayer(id)) map.setLayoutProperty(id, 'visibility', vis)
      }
    }
    setVis(
      [
        'domains-fill',
        'domains-line',
        'centers-heat',
        'centers-circle',
        'footprints-fill',
        'footprints-line',
        'sample-points-circle',
      ],
      mode === 'coverage' ? 'visible' : 'none',
    )
    setVis(
      ['emb-grid-fill', 'emb-grid-line', 'emb-means-circle', 'emb-samples-circle'],
      mode === 'pca' ? 'visible' : 'none',
    )
    setVis(['cluster-points-circle'], mode === 'clusters' ? 'visible' : 'none')
    setVis(['unusual-points-circle'], mode === 'unusual' ? 'visible' : 'none')
    // Neighbor highlights stay available across analysis modes.
    setVis(
      ['neighbor-points-circle'],
      mode === 'coverage' ? 'none' : 'visible',
    )
  }

  // Create map once
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return

    const map = new maplibregl.Map({
      container: containerRef.current,
      style: STYLE_URLS.light,
      center: [10, 20],
      zoom: 1.6,
      maxZoom: 14,
      attributionControl: { compact: true },
    })
    map.addControl(new maplibregl.NavigationControl({ visualizePitch: false }), 'top-right')
    map.addControl(new maplibregl.ScaleControl({ unit: 'metric' }), 'bottom-left')

    const onLoad = () => {
      try {
        ensureOverlayLayers(map, onSelectRef)
        applyAllData(map)
        applyOverlayVisibility(map, overlayMode)
        setBasemapError(null)
        setReady(true)
        ;(window as unknown as { __informMap?: MapLibreMap }).__informMap = map
      } catch (err) {
        setBasemapError(err instanceof Error ? err.message : String(err))
      }
    }

    map.on('error', (e) => {
      const msg = e.error?.message || 'MapLibre error'
      // Style/tile network failures surface here.
      if (/fetch|network|tiles\.openfreemap|style/i.test(msg)) {
        setBasemapError(msg)
      }
    })
    map.on('zoom', () => setZoom(map.getZoom()))
    map.on('moveend', () => {
      const b = map.getBounds()
      onViewportIdleRef.current?.(
        [b.getWest(), b.getSouth(), b.getEast(), b.getNorth()],
        map.getZoom(),
      )
    })

    if (map.isStyleLoaded()) onLoad()
    else map.once('load', onLoad)

    mapRef.current = map
    return () => {
      setReady(false)
      const w = window as unknown as { __informMap?: MapLibreMap }
      if (w.__informMap === map) delete w.__informMap
      map.remove()
      mapRef.current = null
    }
  }, [])

  // Switch basemap style while preserving overlays (skip first mount — map already has light style)
  useEffect(() => {
    if (basemapInitRef.current) {
      basemapInitRef.current = false
      return
    }
    const map = mapRef.current
    if (!map) return
    const url = STYLE_URLS[basemap]
    setReady(false)
    setBasemapError(null)
    let restored = false
    const restoreOverlays = () => {
      if (restored) return
      restored = true
      try {
        ensureOverlayLayers(map, onSelectRef)
        applyAllData(map)
        applyOverlayVisibility(map, overlayMode)
        setReady(true)
        setBasemapError(null)
      } catch (err) {
        setBasemapError(err instanceof Error ? err.message : String(err))
      }
    }
    // Attach before setStyle — cached styles can emit style.load immediately.
    map.once('style.load', restoreOverlays)
    map.setStyle(url)
    // Fallback: some MapLibre builds surface readiness on idle after setStyle.
    const onIdle = () => {
      if (!map.getSource('footprints')) restoreOverlays()
    }
    map.once('idle', onIdle)
    return () => {
      map.off('style.load', restoreOverlays)
      map.off('idle', onIdle)
    }
  }, [basemap]) // eslint-disable-line react-hooks/exhaustive-deps -- style swap; data reapplied on load

  useEffect(() => {
    const map = mapRef.current
    if (!map || !ready || !domains) return
    setGeoJson(map, 'domains', domains)
  }, [domains, ready])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !ready || !centers) return
    setGeoJson(map, 'centers', centers)
  }, [centers, ready])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !ready || !footprints) return
    setGeoJson(map, 'footprints', footprints)
  }, [footprints, ready])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !ready || !points) return
    setGeoJson(map, 'sample-points', points)
  }, [points, ready])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !ready || !embGrid) return
    setGeoJson(map, 'emb-grid', embGrid)
  }, [embGrid, ready])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !ready || !embMeans) return
    setGeoJson(map, 'emb-means', embMeans)
  }, [embMeans, ready])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !ready || !embSamples) return
    setGeoJson(map, 'emb-samples', embSamples)
  }, [embSamples, ready])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !ready || !clusterPoints) return
    setGeoJson(map, 'cluster-points', clusterPoints)
  }, [clusterPoints, ready])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !ready || !unusualPoints) return
    setGeoJson(map, 'unusual-points', unusualPoints)
  }, [unusualPoints, ready])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !ready) return
    setGeoJson(
      map,
      'neighbor-points',
      neighborPoints || { type: 'FeatureCollection', features: [] },
    )
  }, [neighborPoints, ready])

  useEffect(() => {
    const map = mapRef.current
    if (!map || !ready) return
    applyOverlayVisibility(map, overlayMode)
  }, [overlayMode, ready])

  useEffect(() => {
    if (!focus || !mapRef.current || !ready) return
    const map = mapRef.current
    if (focus.bounds) {
      const b = focus.bounds
      const bounds: LngLatBoundsLike = [
        [b[0], b[1]],
        [b[2], b[3]],
      ]
      map.fitBounds(bounds, { padding: 48, maxZoom: 8, duration: 900 })
    } else {
      map.flyTo({
        center: [focus.lon, focus.lat],
        zoom: Math.max(map.getZoom(), 5.5),
        essential: true,
      })
    }
  }, [focus, ready])

  const modeLabel =
    overlayMode === 'clusters'
      ? 'Embedding clusters (MiniBatchKMeans)'
      : overlayMode === 'unusual'
        ? 'Embedding unusualness (within-cluster percentile)'
        : overlayMode === 'pca'
          ? zoom < Z_FOOTPRINT_MIN
            ? 'Advanced: PCA grid aggregates'
            : 'Advanced: PCA product/sample colors'
          : zoom < Z_FOOTPRINT_MIN
            ? 'Global: domain coverage + product-center density'
            : zoom < Z_POINTS_MIN
              ? 'Regional: source-product footprints'
              : 'Local: sampled measurement points (click to inspect)'

  return (
    <div className="map-stage-inner">
      <div className="map-root" ref={containerRef} aria-label="InFORM coverage map" />

      <div className="map-toolbar">
        <div className="basemap-toggle" role="group" aria-label="Basemap">
          <button
            type="button"
            className={basemap === 'light' ? 'active' : ''}
            onClick={() => onBasemapChange('light')}
          >
            Light
          </button>
          <button
            type="button"
            className={basemap === 'dark' ? 'active' : ''}
            onClick={() => onBasemapChange('dark')}
          >
            Dark
          </button>
        </div>
        <div className="basemap-toggle wrap" role="group" aria-label="Overlay">
          <button
            type="button"
            className={overlayMode === 'coverage' ? 'active' : ''}
            onClick={() => onOverlayModeChange('coverage')}
          >
            Coverage
          </button>
          <button
            type="button"
            className={overlayMode === 'clusters' ? 'active' : ''}
            onClick={() => onOverlayModeChange('clusters')}
          >
            Clusters
          </button>
          <button
            type="button"
            className={overlayMode === 'unusual' ? 'active' : ''}
            onClick={() => onOverlayModeChange('unusual')}
          >
            Unusual
          </button>
          <button
            type="button"
            className={overlayMode === 'pca' ? 'active' : ''}
            onClick={() => onOverlayModeChange('pca')}
          >
            PCA
          </button>
        </div>
        <div className="zoom-chip">z {zoom.toFixed(1)} · {modeLabel}</div>
      </div>

      <aside className="map-legend" aria-label="Map legend">
        {overlayMode === 'coverage' ? (
          <>
            <h3>Domains</h3>
            <ul>
              {corpora.map((c) => (
                <li key={c.corpus_id}>
                  <span className="swatch" style={{ background: c.color }} />
                  {c.display_domain}
                </li>
              ))}
            </ul>
            <p className="legend-note">
              Low zoom: density · Mid: footprints · High (≥{Z_POINTS_MIN}): samples
            </p>
          </>
        ) : overlayMode === 'clusters' ? (
          <>
            <h3>Clusters</h3>
            <p className="legend-note">
              Globally consistent MiniBatchKMeans on a domain-balanced sample. Numeric IDs only —
              not hazard labels.
            </p>
          </>
        ) : overlayMode === 'unusual' ? (
          <>
            <h3>Unusualness</h3>
            <p className="legend-note">
              Embedding distance to cluster centroid (within-cluster percentile). Not confirmed
              deformation or hazard probability.
            </p>
          </>
        ) : (
          <>
            <h3>PCA RGB (advanced)</h3>
            <p className="legend-note">
              Globally consistent PCA → RGB. Prefer Clusters + Similar Points for scientific
              interpretation.
            </p>
          </>
        )}
      </aside>

      {basemapError && (
        <div className="banner error map-banner">
          Basemap issue: {basemapError}. Overlay layers may still work.
        </div>
      )}

      <div className="map-caption">
        Basemap: OpenFreeMap {basemap === 'light' ? 'Liberty' : 'Dark'} · Overlay: {overlayMode}.
      </div>
    </div>
  )
}
