/**
 * Perceptually uniform scientific colormaps (256-entry RGB lookup tables)
 * for 60fps Canvas field & error rendering.
 */

export type ColormapName = "inferno" | "magma-error" | "ocean";

type Stop = [number, [number, number, number]];

const STOPS: Record<ColormapName, Stop[]> = {
  inferno: [
    [0.0, [5, 5, 7]],
    [0.2, [45, 8, 56]],
    [0.45, [158, 27, 66]],
    [0.7, [225, 77, 42]],
    [0.88, [249, 168, 37]],
    [1.0, [255, 247, 204]],
  ],
  "magma-error": [
    [0.0, [9, 10, 16]],
    [0.25, [59, 15, 112]],
    [0.55, [182, 54, 121]],
    [0.82, [251, 136, 97]],
    [1.0, [252, 253, 191]],
  ],
  ocean: [
    [0.0, [5, 7, 15]],
    [0.3, [12, 44, 82]],
    [0.65, [14, 145, 185]],
    [1.0, [165, 243, 252]],
  ],
};

const LUT_CACHE: Partial<Record<ColormapName, Uint8ClampedArray>> = {};

export function getColormapLUT(name: ColormapName): Uint8ClampedArray {
  const cached = LUT_CACHE[name];
  if (cached) return cached;

  const stops = STOPS[name];
  const lut = new Uint8ClampedArray(256 * 3);

  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = stops[0];
    let s1 = stops[stops.length - 1];
    for (let j = 0; j < stops.length - 1; j++) {
      if (t >= stops[j][0] && t <= stops[j + 1][0]) {
        s0 = stops[j];
        s1 = stops[j + 1];
        break;
      }
    }
    const span = Math.max(1e-6, s1[0] - s0[0]);
    const u = Math.min(1, Math.max(0, (t - s0[0]) / span));
    lut[i * 3] = Math.round(s0[1][0] + (s1[1][0] - s0[1][0]) * u);
    lut[i * 3 + 1] = Math.round(s0[1][1] + (s1[1][1] - s0[1][1]) * u);
    lut[i * 3 + 2] = Math.round(s0[1][2] + (s1[1][2] - s0[1][2]) * u);
  }

  LUT_CACHE[name] = lut;
  return lut;
}

export function sampleColormapCSS(name: ColormapName, t: number): string {
  const lut = getColormapLUT(name);
  const idx = Math.min(255, Math.max(0, Math.round(t * 255))) * 3;
  return `rgb(${lut[idx]}, ${lut[idx + 1]}, ${lut[idx + 2]})`;
}

export function colormapGradientCSS(name: ColormapName, direction = "to right"): string {
  const stops = STOPS[name]
    .map(([pos, [r, g, b]]) => `rgb(${r},${g},${b}) ${Math.round(pos * 100)}%`)
    .join(", ");
  return `linear-gradient(${direction}, ${stops})`;
}
