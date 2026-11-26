import { useEffect, useMemo, useRef, useState } from 'react'
import {
  fetchCatalog,
  fetchCenters,
  fetchClusterMap,
  fetchDomains,
  fetchEmbeddingGrid,
  fetchEmbeddingPoint,
  fetchEmbeddingProductMeans,
  fetchEmbeddingSamples,
  fetchFootprints,
  fetchSamplePoints,
  fetchSummary,
  fetchTimeSeries,
  fetchUnusualMap,
  isPublicDemoBuild,
  type CatalogSummary,
  type EmbeddingPointInfo,
  type ProductMeta,
  type SimilarNeighbor,
  type TimeSeriesResponse,
} from './api'
import { CatalogPanel, type LocationHit } from './components/CatalogPanel'
import { ClusterPanel } from './components/ClusterPanel'
import {
  CoverageMap,
  type BasemapMode,
  type OverlayMode,
  type SelectedPoint,
} from './components/CoverageMap'
import { SimilarPointsPanel } from './components/SimilarPointsPanel'
import { TimeSeriesPanel } from './components/TimeSeriesPanel'
import './App.css'

const EMPTY_FC: GeoJSON.FeatureCollection = { type: 'FeatureCollection', features: [] }
const PUBLIC_DEMO = isPublicDemoBuild()

export default function App() {
  const [summary, setSummary] = useState<CatalogSummary | null>(null)
  const [allProducts, setAllProducts] = useState<ProductMeta[]>([])
  const [footprints, setFootprints] = useState<GeoJSON.FeatureCollection | null>(null)
  const [centers, setCenters] = useState<GeoJSON.FeatureCollection | null>(null)
  const [domains, setDomains] = useState<GeoJSON.FeatureCollection | null>(null)
  const [points, setPoints] = useState<GeoJSON.FeatureCollection | null>(null)
  const [embGrid, setEmbGrid] = useState<GeoJSON.FeatureCollection | null>(null)
  const [embMeans, setEmbMeans] = useState<GeoJSON.FeatureCollection | null>(null)
  const [embSamples, setEmbSamples] = useState<GeoJSON.FeatureCollection | null>(EMPTY_FC)
  const [clusterPoints, setClusterPoints] = useState<GeoJSON.FeatureCollection | null>(EMPTY_FC)
  const [unusualPoints, setUnusualPoints] = useState<GeoJSON.FeatureCollection | null>(EMPTY_FC)
  const [neighborPoints, setNeighborPoints] = useState<GeoJSON.FeatureCollection | null>(EMPTY_FC)
  const [selectedCorpus, setSelectedCorpus] = useState<string | null>(null)
  const [selectedProduct, setSelectedProduct] = useState<ProductMeta | null>(null)
  const [selectedPoint, setSelectedPoint] = useState<SelectedPoint | null>(null)
  const [selectedClusterId, setSelectedClusterId] = useState<number | null>(null)
  const [series, setSeries] = useState<TimeSeriesResponse | null>(null)
  const [embeddingInfo, setEmbeddingInfo] = useState<EmbeddingPointInfo | null>(null)
  const [loadingSeries, setLoadingSeries] = useState(false)
  const [seriesError, setSeriesError] = useState<string | null>(null)
  const [referenceMode, setReferenceMode] = useState<'raw' | 'first_finite'>('raw')
  const [displayUnit, setDisplayUnit] = useState('')
  const [bootError, setBootError] = useState<string | null>(null)
  const [basemap, setBasemap] = useState<BasemapMode>('light')
  const [overlayMode, setOverlayMode] = useState<OverlayMode>('coverage')
  const [focus, setFocus] = useState<{
    lon: number
    lat: number
    bounds?: [number, number, number, number]
  } | null>(null)
  const sampleReqRef = useRef(0)

  useEffect(() => {
    let cancelled = false
    ;(async () => {
      try {
        const [sum, cat] = await Promise.all([fetchSummary(), fetchCatalog()])
        if (cancelled) return
        setSummary(sum)
        setAllProducts(cat.products)
      } catch (err) {
        if (!cancelled) setBootError(err instanceof Error ? err.message : String(err))
      }
    })()
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    let cancelled = false
    ;(async () => {
      try {
        const [fp, ctr, dom, pts] = await Promise.all([
          fetchFootprints(selectedCorpus ?? undefined),
          fetchCenters(selectedCorpus ?? undefined),
          fetchDomains(selectedCorpus ?? undefined),
          fetchSamplePoints({
            corpus_id: selectedCorpus ?? undefined,
            product_id: selectedProduct?.product_id,
          }),
        ])
        if (cancelled) return
        setFootprints(fp)
        setCenters(ctr)
        setDomains(dom)
        setPoints(pts)
        setBootError(null)
      } catch (err) {
        if (!cancelled) setBootError(err instanceof Error ? err.message : String(err))
      }
    })()
    return () => {
      cancelled = true
    }
  }, [selectedCorpus, selectedProduct?.product_id])

  useEffect(() => {
    let cancelled = false
    ;(async () => {
      try {
        const [grid, means, clusters, unusual] = await Promise.all([
          fetchEmbeddingGrid('1deg'),
          fetchEmbeddingProductMeans(selectedCorpus ?? undefined),
          fetchClusterMap({
            corpus_id: selectedCorpus ?? undefined,
            cluster_id: selectedClusterId ?? undefined,
          }),
          fetchUnusualMap({ corpus_id: selectedCorpus ?? undefined, min_percentile: 90 }),
        ])
        if (cancelled) return
        setEmbGrid(grid)
        setEmbMeans(means)
        setClusterPoints(clusters)
        setUnusualPoints(unusual)
      } catch {
        if (!cancelled) {
          setEmbGrid(EMPTY_FC)
          setEmbMeans(EMPTY_FC)
        }
      }
    })()
    return () => {
      cancelled = true
    }
  }, [selectedCorpus, selectedClusterId])

  useEffect(() => {
    if (!selectedPoint) {
      setSeries(null)
      setEmbeddingInfo(null)
      return
    }
    let cancelled = false
    setLoadingSeries(true)
    setSeriesError(null)
    fetchTimeSeries({
      product_id: selectedPoint.product_id,
      point_id: selectedPoint.point_id,
      reference_mode: referenceMode,
      display_unit: displayUnit || undefined,
    })
      .then((data) => {
        if (!cancelled) setSeries(data)
      })
      .catch((err) => {
        if (!cancelled) setSeriesError(err instanceof Error ? err.message : String(err))
      })
      .finally(() => {
        if (!cancelled) setLoadingSeries(false)
      })

    if (!PUBLIC_DEMO) {
      fetchEmbeddingPoint(selectedPoint.product_id, selectedPoint.point_id)
        .then((info) => {
          if (!cancelled) setEmbeddingInfo(info)
        })
        .catch(() => {
          if (!cancelled) setEmbeddingInfo(null)
        })
    } else {
      setEmbeddingInfo(null)
    }

    return () => {
      cancelled = true
    }
  }, [selectedPoint, referenceMode, displayUnit])

  const corpora = useMemo(() => summary?.corpora ?? [], [summary])

  const boundsOfProducts = (list: ProductMeta[]) => {
    if (!list.length) return null
    let minLon = Infinity
    let minLat = Infinity
    let maxLon = -Infinity
    let maxLat = -Infinity
    for (const p of list) {
      minLon = Math.min(minLon, Number(p.min_lon ?? p.center_lon))
      minLat = Math.min(minLat, Number(p.min_lat ?? p.center_lat))
      maxLon = Math.max(maxLon, Number(p.max_lon ?? p.center_lon))
      maxLat = Math.max(maxLat, Number(p.max_lat ?? p.center_lat))
    }
    return {
      lon: (minLon + maxLon) / 2,
      lat: (minLat + maxLat) / 2,
      bounds: [minLon, minLat, maxLon, maxLat] as [number, number, number, number],
    }
  }

  const focusProduct = (p: ProductMeta) => {
    setSelectedProduct(p)
    if (p.min_lon != null && p.min_lat != null && p.max_lon != null && p.max_lat != null) {
      setFocus({
        lon: p.center_lon,
        lat: p.center_lat,
        bounds: [p.min_lon, p.min_lat, p.max_lon, p.max_lat],
      })
    } else {
      setFocus({ lon: p.center_lon, lat: p.center_lat })
    }
  }

  const onFocusLocation = (hit: LocationHit) => {
    if (hit.kind === 'domain') {
      setSelectedCorpus(hit.corpusId)
      setSelectedProduct(null)
      zoomToCorpus(hit.corpusId)
      return
    }
    if (hit.kind === 'place') {
      setSelectedProduct(null)
      const focus = boundsOfProducts(hit.products)
      if (focus) setFocus(focus)
      return
    }
    focusProduct(hit.product)
  }

  const zoomToCorpus = (corpusId: string | null) => {
    const feats = (footprints?.features || []).filter((f) =>
      corpusId ? f.properties?.corpus_id === corpusId : true,
    )
    if (!feats.length) {
      setFocus({ lon: 10, lat: 20, bounds: [-160, -55, 170, 75] })
      return
    }
    let minLon = Infinity
    let minLat = Infinity
    let maxLon = -Infinity
    let maxLat = -Infinity
    for (const f of feats) {
      const p = f.properties || {}
      const a = Number(p.min_lon ?? p.center_lon)
      const b = Number(p.min_lat ?? p.center_lat)
      const c = Number(p.max_lon ?? p.center_lon)
      const d = Number(p.max_lat ?? p.center_lat)
      minLon = Math.min(minLon, a)
      minLat = Math.min(minLat, b)
      maxLon = Math.max(maxLon, c)
      maxLat = Math.max(maxLat, d)
    }
    setFocus({
      lon: (minLon + maxLon) / 2,
      lat: (minLat + maxLat) / 2,
      bounds: [minLon, minLat, maxLon, maxLat],
    })
  }

  const onViewportIdle = (bbox: [number, number, number, number], zoom: number) => {
    if (overlayMode !== 'pca' || zoom < 5.5) return
    const req = ++sampleReqRef.current
    const [west, south, east, north] = bbox
    fetchEmbeddingSamples({
      west,
      south,
      east,
      north,
      product_id: selectedProduct?.product_id,
      corpus_id: selectedCorpus ?? undefined,
      limit: selectedProduct ? 4000 : 2500,
    })
      .then((gj) => {
        if (req !== sampleReqRef.current) return
        setEmbSamples(gj)
      })
      .catch(() => {
        if (req !== sampleReqRef.current) return
        setEmbSamples(EMPTY_FC)
      })
  }

  const onNeighborsChanged = (neighbors: SimilarNeighbor[]) => {
    setNeighborPoints({
      type: 'FeatureCollection',
      features: neighbors.map((n) => ({
        type: 'Feature',
        geometry: { type: 'Point', coordinates: [n.lon, n.lat] },
        properties: {
          product_id: n.product_id,
          point_id: n.point_id,
          corpus_id: n.corpus_id,
          display_domain: n.display_domain,
          cosine_similarity: n.cosine_similarity,
        },
      })),
    })
  }

  return (
    <div className="app-shell">
      <CatalogPanel
        summary={summary}
        corpora={corpora}
        products={allProducts}
        selectedCorpus={selectedCorpus}
        publicDemo={PUBLIC_DEMO}
        onCorpusChange={(id) => {
          setSelectedCorpus(id)
          setSelectedProduct(null)
        }}
        onZoomToCorpus={zoomToCorpus}
        onFocusLocation={onFocusLocation}
      />

      <main className="map-stage">
        {bootError && <div className="banner error">{bootError}</div>}
        <CoverageMap
          footprints={footprints}
          centers={centers}
          domains={domains}
          points={points}
          embGrid={embGrid}
          embMeans={embMeans}
          embSamples={embSamples}
          clusterPoints={clusterPoints}
          unusualPoints={unusualPoints}
          neighborPoints={neighborPoints}
          corpora={corpora}
          basemap={basemap}
          onBasemapChange={setBasemap}
          overlayMode={overlayMode}
          onOverlayModeChange={setOverlayMode}
          focus={focus}
          onViewportIdle={onViewportIdle}
          onSelectPoint={(pt) => {
            setSelectedPoint(pt)
            setSelectedProduct(
              allProducts.find((p) => p.product_id === pt.product_id) ?? selectedProduct,
            )
          }}
        />
      </main>

      <aside className="panel inspector-panel analysis-stack">
        <TimeSeriesPanel
          selected={selectedPoint}
          series={series}
          embeddingInfo={embeddingInfo}
          loading={loadingSeries}
          error={seriesError}
          referenceMode={referenceMode}
          displayUnit={displayUnit}
          onReferenceMode={setReferenceMode}
          onDisplayUnit={setDisplayUnit}
          onClose={() => setSelectedPoint(null)}
        />
        <SimilarPointsPanel
          selected={selectedPoint}
          onNeighborsChanged={onNeighborsChanged}
          onFocusNeighbor={(n) => {
            setFocus({ lon: n.lon, lat: n.lat })
            if (overlayMode === 'coverage') setOverlayMode('clusters')
          }}
        />
        <ClusterPanel
          selectedClusterId={selectedClusterId}
          onSelectCluster={(id) => {
            setSelectedClusterId(id)
            if (id != null) setOverlayMode('clusters')
          }}
        />
      </aside>
    </div>
  )
}
