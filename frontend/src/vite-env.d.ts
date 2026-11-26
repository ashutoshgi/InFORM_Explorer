/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_PUBLIC_DEMO?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}

declare module 'plotly.js-dist-min' {
  const Plotly: unknown
  export default Plotly
}

declare namespace GeoJSON {
  interface FeatureCollection {
    type: 'FeatureCollection'
    features: Feature[]
  }
  interface Feature {
    type: 'Feature'
    geometry: Geometry
    properties: Record<string, unknown> | null
  }
  interface Point {
    type: 'Point'
    coordinates: number[]
  }
  type Geometry =
    | Point
    | { type: 'Polygon'; coordinates: number[][][] }
    | { type: 'MultiPolygon'; coordinates: number[][][][] }
}
