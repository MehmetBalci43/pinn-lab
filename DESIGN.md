---
name: "PINN Lab — Obsidian Scientific Studio"
description: "Modular scientific simulation & PINN research workspace with pitch-black obsidian surfaces, per-module perceptually uniform colormaps, cyan sensor telemetry, dual Viewport/Workbench layouts, and strict tabular monospace readouts."
---

## 1. Overview & Philosophy

**PINN Lab** is a scientific research workspace inspired by Houdini, Blender, and computational physics instruments. Rather than a generic SaaS dashboard, it separates **physical intuition** from **quantitative inverse analysis** using two tailored workspace modes on a unified pitch-black obsidian foundation.

- **Personality:** Precision-engineered, austere, high-contrast, scientifically honest.
- **Modularity Rule:** Core UI chrome is strictly **neutral obsidian + crisp white/cyan telemetry**. Domain-specific colormaps and accent colors (e.g., Inferno/Magma for Heat Transfer, Ocean/Cyan for Hydrology, Viridis/Violet for Wave PDEs) are injected per research module.

---

## 2. Color System

### Core Neutral Surfaces (Module-Agnostic)
```yaml
surfaces:
  canvas: "#050507"        # Pitch-black viewport ground
  base: "#0B0C0F"          # Workbench background
  panel: "#111216"         # Docked analysis panels & cards
  panel-elevated: "#181A20"# Active controls, hover states, tooltips
  hud-glass: "rgba(11, 12, 15, 0.78)" # Translucent HUD with backdrop-blur(12px)
  border-hairline: "rgba(255, 255, 255, 0.09)"
  border-strong: "rgba(255, 255, 255, 0.18)"

text:
  primary: "#F0F1F5"       # Primary labels & values
  secondary: "#9499A8"     # Axis labels, units, metadata
  muted: "#5A6070"         # Disabled states, subtle grid ticks
```

### Semantic & Telemetry Colors
```yaml
semantic:
  sensor-cyan: "#22D3EE"   # Embedded sensor probes, Exact analytical reference
  phase-adam: "#818CF8"    # Adam optimizer phase indicator
  phase-lbfgs: "#34D399"   # L-BFGS second-order refinement phase indicator
  success: "#34D399"       # Converged / <1% error badge
  warning: "#FBBF24"       # Moderate error / stress-test caution
  danger: "#FB7185"        # Divergent / high error / unnormalized baseline
```

### Module 01 Theme — Thermal (Inferno / Magma)
```yaml
module_01_thermal:
  accent: "#FF6B2C"        # Molten orange (Predicted curve, heat flux vectors, active scrubber)
  accent-soft: "rgba(255, 107, 44, 0.16)"
  colormap_stops:
    - "#050507"            # 0.00 — Ambient / cold
    - "#2D0838"            # 0.25 — Deep magma purple
    - "#9E1B42"            # 0.50 — Crimson
    - "#E14D2A"            # 0.72 — Molten orange
    - "#F9A825"            # 0.88 — Amber
    - "#FFF7CC"            # 1.00 — Incandescent peak
```

---

## 3. Typography

Two tightly paired typefaces — no third font family:
- **UI & Headings:** `Space Grotesk` (geometric, technical clarity).
- **Numbers, Telemetry, Equations & IDs:** `JetBrains Mono` with mandatory `font-variant-numeric: tabular-nums` so scrubbing epochs at 60 FPS never causes layout jitter.

```yaml
typography:
  module-index:  { font: "JetBrains Mono", size: 11px, weight: 600, tracking: "0.14em", transform: uppercase }
  title-lg:      { font: "Space Grotesk",  size: 20px, weight: 600, tracking: "-0.02em" }
  panel-title:   { font: "Space Grotesk",  size: 13px, weight: 600, tracking: "0.04em", transform: uppercase }
  body-sm:       { font: "Space Grotesk",  size: 13px, weight: 400, lineHeight: 1.5 }
  metric-xl:     { font: "JetBrains Mono", size: 22px, weight: 700, tracking: "-0.03em", tabular: true }
  metric-md:     { font: "JetBrains Mono", size: 13px, weight: 500, tabular: true }
  axis-tick:     { font: "JetBrains Mono", size: 10px, weight: 400, tabular: true }
```

---

## 4. Dual Layout Architecture

1. **Viewport Mode (Live Physics Intuition):**
   - Full-bleed obsidian HTML5 Canvas occupying the primary workspace.
   - Translucent dark-glass HUD panels (`hud-glass` + `backdrop-blur-md` + `border-hairline`) pinned cleanly at edges with `16px–20px` inset.
   - All telemetry readouts use a subtle dark scrim (`rgba(5, 5, 7, 0.72)`) so bright incandescent fields never reduce text legibility.
2. **Workbench Mode (PINN Inverse Analysis & Comparison):**
   - Clean hairline-divided Obsidian grid (`1px` borders, `12px` gaps) displaying simultaneous linked scientific views:
     - 2D `(x, t)` Field / Error Heatmap Canvas + Colorbar
     - 1D Spatial & Temporal Slice Comparison (Exact vs. Predicted + Noisy Sensors)
     - Log-Scale Multi-Component Loss Curves (`Data`, `PDE`, `LBC`, `RBC`, `IC`)
     - Inverse Parameter Convergence ($\hat{\alpha}$, $\hat{q}_w$ vs. True & Paper Table 1)
   - Persistent bottom **Epoch Scrubber Bar** driving all views synchronously at 60 FPS.

---

## 5. Scientific Component Specifications

- **Epoch Scrubber Bar:** Pill/bar dock with Play/Pause, step readout, speed selector (`0.5×`, `1×`, `2×`), and a visual color-coded track showing the **Adam → L-BFGS** phase transition point.
- **Scientific Charts:**
  - Exact analytical reference: `#22D3EE` (Sensor Cyan), dashed or clean circles.
  - PINN prediction: Module accent (`#FF6B2C`), crisp solid stroke (`2px`).
  - Noisy sensor observations: `#22D3EE` at `55%` opacity, small triangles/dots.
  - Vertical dashed cursor synced to active epoch; subtle `rgba(255,255,255,0.06)` gridlines.
- **Colorbar Scale:** Vertical/horizontal gradient bar matching the active Canvas LUT (`Inferno/Magma`) with `JetBrains Mono` min/mid/max tick labels and physical unit.
- **KaTeX Equation Display:** Rendered directly on `#0B0C0F` / `hud-glass` with `#F0F1F5` foreground and subtle `1px` border.
- **Experiment Selector & Diff Strip:** Compact preset switcher showing noise level, optimizer schedule, wall-clock time, and color-coded relative error badges (`<1%` emerald, `1–5%` amber, `>5%` rose).

---

## 6. Motion & Micro-Interactions

- Panel/tab transitions: `140ms ease-out` (no bounce/spring overshoot).
- Canvas physics & epoch scrubbing: continuous `60fps` via `requestAnimationFrame` with zero React re-render overhead inside the Canvas draw loop.
