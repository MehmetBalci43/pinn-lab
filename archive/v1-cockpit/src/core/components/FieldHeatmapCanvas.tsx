import { useEffect, useMemo, useRef, useState } from "react";
import { LoadedExperiment, readFieldSlice } from "../types/experiment";
import {
  ColormapName,
  colormapGradientCSS,
  getColormapLUT,
} from "../utils/colormaps";

export type HeatmapViewMode = "predicted" | "exact" | "error";

interface FieldHeatmapCanvasProps {
  experiment: LoadedExperiment;
  snapshotIndex: number;
  selectedTIdx: number;
  selectedXIdx: number;
  onSelectCoord?: (tIdx: number, xIdx: number) => void;
}

export function FieldHeatmapCanvas({
  experiment,
  snapshotIndex,
  selectedTIdx,
  selectedXIdx,
  onSelectCoord,
}: FieldHeatmapCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [mode, setMode] = useState<HeatmapViewMode>("error");
  const [showSensors, setShowSensors] = useState(true);
  const [hoverInfo, setHoverInfo] = useState<{
    x: number;
    t: number;
    val: number;
    exact: number;
    pred: number;
  } | null>(null);

  const { bundle, buffer, exactField } = experiment;
  const tAxis = bundle.axes[0]; // Time
  const xAxis = bundle.axes[1]; // Location
  const nt = tAxis.size;
  const nx = xAxis.size;

  const snap = bundle.binary.snapshots[snapshotIndex] ?? bundle.binary.snapshots[0];
  const predField = useMemo(
    () => readFieldSlice(buffer, snap.pred_slice),
    [buffer, snap]
  );

  // Compute display field and min/max scale
  const { displayField, minVal, maxVal, cmapName } = useMemo(() => {
    const out = new Float32Array(nt * nx);
    if (mode === "exact") {
      out.set(exactField);
      return {
        displayField: out,
        minVal: bundle.binary.exact_slice.min,
        maxVal: Math.max(1e-6, bundle.binary.exact_slice.max),
        cmapName: "inferno" as ColormapName,
      };
    }
    if (mode === "predicted") {
      out.set(predField);
      return {
        displayField: out,
        minVal: bundle.binary.exact_slice.min,
        maxVal: Math.max(1e-6, bundle.binary.exact_slice.max),
        cmapName: "inferno" as ColormapName,
      };
    }
    // Absolute error |T - T_hat|
    let maxErr = 0.05;
    for (let i = 0; i < out.length; i++) {
      const e = Math.abs(exactField[i] - predField[i]);
      out[i] = e;
      if (e > maxErr) maxErr = e;
    }
    return {
      displayField: out,
      minVal: 0,
      maxVal: maxErr,
      cmapName: "magma-error" as ColormapName,
    };
  }, [mode, exactField, predField, nt, nx, bundle.binary.exact_slice]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const lut = getColormapLUT(cmapName);

    // Create offscreen ImageData at native grid resolution (nx x nt)
    // x -> horizontal (left to right), t -> vertical (bottom = 0, top = t_max)
    const offscreen = document.createElement("canvas");
    offscreen.width = nx;
    offscreen.height = nt;
    const octx = offscreen.getContext("2d");
    if (!octx) return;
    const img = octx.createImageData(nx, nt);
    const span = Math.max(1e-6, maxVal - minVal);

    for (let ti = 0; ti < nt; ti++) {
      const rowY = nt - 1 - ti; // t=0 at bottom, t_max at top
      for (let xi = 0; xi < nx; xi++) {
        const v = displayField[ti * nx + xi];
        const norm = Math.min(1, Math.max(0, (v - minVal) / span));
        const lutIdx = Math.round(norm * 255) * 3;
        const pIdx = (rowY * nx + xi) * 4;
        img.data[pIdx] = lut[lutIdx];
        img.data[pIdx + 1] = lut[lutIdx + 1];
        img.data[pIdx + 2] = lut[lutIdx + 2];
        img.data[pIdx + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);

    const draw = () => {
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (w <= 0 || h <= 0) return;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.max(1, Math.floor(w * dpr));
      canvas.height = Math.max(1, Math.floor(h * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(offscreen, 0, 0, w, h);

      // Optional sensor spatial coverage band
      if (showSensors) {
        const [sMin, sMax] = bundle.sensors.spatial_range;
        const x1 = ((sMin - xAxis.min) / (xAxis.max - xAxis.min)) * w;
        const x2 = ((sMax - xAxis.min) / (xAxis.max - xAxis.min)) * w;
        ctx.strokeStyle = "rgba(34, 211, 238, 0.55)";
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(x1, 2, Math.max(2, x2 - x1), h - 4);
        ctx.setLineDash([]);
      }

      // Active slice crosshairs (synced with 1D SliceProfileChart)
      const cx = (selectedXIdx / Math.max(1, nx - 1)) * w;
      const cy = (1 - selectedTIdx / Math.max(1, nt - 1)) * h;
      ctx.strokeStyle = "rgba(255, 255, 255, 0.45)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, 0);
      ctx.lineTo(cx, h);
      ctx.moveTo(0, cy);
      ctx.lineTo(w, cy);
      ctx.stroke();
      ctx.setLineDash([]);
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(canvas);
    return () => ro.disconnect();
  }, [
    displayField,
    minVal,
    maxVal,
    cmapName,
    nx,
    nt,
    showSensors,
    bundle.sensors.spatial_range,
    xAxis,
    selectedTIdx,
    selectedXIdx,
  ]);

  const handlePointer = (e: React.MouseEvent<HTMLCanvasElement>, click = false) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const u = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const v = Math.min(1, Math.max(0, 1 - (e.clientY - rect.top) / rect.height));
    const xi = Math.round(u * (nx - 1));
    const ti = Math.round(v * (nt - 1));
    const idx = ti * nx + xi;
    setHoverInfo({
      x: xAxis.values[xi],
      t: tAxis.values[ti],
      val: displayField[idx],
      exact: exactField[idx],
      pred: predField[idx],
    });
    if (click && onSelectCoord) {
      onSelectCoord(ti, xi);
    }
  };

  return (
    <div className="panel-surface flex flex-col rounded-lg p-3.5">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="font-mono text-[11px] font-semibold tracking-[0.1em] text-[#F0F1F5] uppercase">
            2D Spatio-Temporal Contour ({xAxis.name}, {tAxis.name})
          </h3>
          <p className="text-[11px] text-[#9499A8]">
            Click anywhere to reposition 1D slice crosshairs
          </p>
        </div>

        <div className="flex items-center gap-1.5">
          <div className="flex rounded-md border border-white/10 bg-[#050507] p-0.5 font-mono text-[10px]">
            {(
              [
                { id: "error", label: "|Error|" },
                { id: "predicted", label: "Predicted" },
                { id: "exact", label: "Exact" },
              ] as { id: HeatmapViewMode; label: string }[]
            ).map((tab) => (
              <button
                key={tab.id}
                onClick={() => setMode(tab.id)}
                className={`rounded px-2 py-1 transition ${
                  mode === tab.id
                    ? "bg-[#FF6B2C] font-semibold text-[#050507]"
                    : "text-[#9499A8] hover:text-[#F0F1F5]"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
          <button
            onClick={() => setShowSensors((s) => !s)}
            className={`rounded-md border px-2 py-1 font-mono text-[10px] transition ${
              showSensors
                ? "border-[#22D3EE]/50 bg-[#22D3EE]/10 text-[#22D3EE]"
                : "border-white/10 text-[#9499A8] hover:text-[#F0F1F5]"
            }`}
          >
            Sensors
          </button>
        </div>
      </div>

      {/* Canvas + Y-axis + Colorbar */}
      <div className="mt-3 flex items-stretch gap-2.5">
        {/* Y-axis ticks (Time) */}
        <div className="flex flex-col justify-between py-0.5 text-right font-mono text-[10px] tabular-nums text-[#9499A8]">
          <span>{tAxis.max.toFixed(0)}s</span>
          <span>{(tAxis.max * 0.5).toFixed(0)}s</span>
          <span>0s</span>
        </div>

        {/* Heatmap Canvas */}
        <div className="relative flex-1">
          <canvas
            ref={canvasRef}
            onMouseMove={(e) => handlePointer(e, false)}
            onClick={(e) => handlePointer(e, true)}
            onMouseLeave={() => setHoverInfo(null)}
            className="h-[220px] w-full cursor-crosshair rounded border border-white/10"
          />
          {hoverInfo && (
            <div className="pointer-events-none absolute top-2 left-2 rounded border border-white/15 bg-[#050507]/85 px-2.5 py-1.5 font-mono text-[10.5px] tabular-nums backdrop-blur-sm">
              <div className="text-[#9499A8]">
                x={hoverInfo.x.toFixed(2)}m · t={hoverInfo.t.toFixed(0)}s
              </div>
              <div className="mt-0.5 flex gap-3">
                <span className="text-[#22D3EE]">Exact: {hoverInfo.exact.toFixed(2)}°C</span>
                <span className="text-[#FF6B2C]">Pred: {hoverInfo.pred.toFixed(2)}°C</span>
                <span className="text-[#F0F1F5]">
                  |Δ|: {Math.abs(hoverInfo.exact - hoverInfo.pred).toFixed(2)}°C
                </span>
              </div>
            </div>
          )}
        </div>

        {/* Vertical Colorbar */}
        <div className="flex items-stretch gap-1.5">
          <div
            className="w-3 rounded-sm border border-white/15"
            style={{ background: colormapGradientCSS(cmapName, "to top") }}
          />
          <div className="flex flex-col justify-between font-mono text-[10px] tabular-nums text-[#9499A8]">
            <span>{maxVal.toFixed(2)}</span>
            <span>{((minVal + maxVal) * 0.5).toFixed(2)}</span>
            <span>{minVal.toFixed(2)}</span>
          </div>
        </div>
      </div>

      {/* X-axis ticks */}
      <div className="mt-1.5 flex justify-between pl-10 pr-12 font-mono text-[10px] tabular-nums text-[#9499A8]">
        <span>{xAxis.min.toFixed(1)} m</span>
        <span>
          {xAxis.label} ({xAxis.unit}) — {bundle.sensors.region_label}
        </span>
        <span>{xAxis.max.toFixed(1)} m</span>
      </div>
    </div>
  );
}
