import { Pause, Play, SkipBack, SkipForward } from "lucide-react";
import { SnapshotEntry } from "../types/experiment";

interface EpochPlayerProps {
  snapshots: SnapshotEntry[];
  activeIndex: number;
  onChangeIndex: (idx: number) => void;
  playing: boolean;
  onTogglePlay: () => void;
  speedMs: number;
  onChangeSpeedMs: (ms: number) => void;
}

export function EpochPlayer({
  snapshots,
  activeIndex,
  onChangeIndex,
  playing,
  onTogglePlay,
  speedMs,
  onChangeSpeedMs,
}: EpochPlayerProps) {
  const maxIdx = Math.max(0, snapshots.length - 1);
  const current = snapshots[activeIndex] ?? snapshots[0];

  // Find where L-BFGS phase begins (if present)
  const lbfgsStartIdx = snapshots.findIndex((s) => s.phase === "lbfgs");
  const lbfgsPct =
    lbfgsStartIdx > 0 && maxIdx > 0 ? (lbfgsStartIdx / maxIdx) * 100 : null;
  const progressPct = maxIdx > 0 ? (activeIndex / maxIdx) * 100 : 0;

  return (
    <div className="flex flex-wrap items-center gap-3 border-t border-white/10 bg-[#0B0C0F]/95 px-4 py-2.5 backdrop-blur-md">
      {/* Transport Controls */}
      <div className="flex items-center gap-1.5">
        <button
          onClick={() => onChangeIndex(0)}
          className="flex h-7 w-7 items-center justify-center rounded-md border border-white/10 text-[#9499A8] transition hover:bg-white/10 hover:text-[#F0F1F5]"
          title="First Snapshot (Step 0)"
        >
          <SkipBack className="h-3.5 w-3.5" />
        </button>
        <button
          onClick={onTogglePlay}
          className="flex h-8 w-8 items-center justify-center rounded-full bg-[#FF6B2C] text-[#050507] transition hover:brightness-110"
          title={playing ? "Pause Epoch Playback" : "Play Epoch Playback"}
        >
          {playing ? (
            <Pause className="h-4 w-4" />
          ) : (
            <Play className="h-4 w-4 translate-x-px" />
          )}
        </button>
        <button
          onClick={() => onChangeIndex(maxIdx)}
          className="flex h-7 w-7 items-center justify-center rounded-md border border-white/10 text-[#9499A8] transition hover:bg-white/10 hover:text-[#F0F1F5]"
          title="Final Converged Snapshot"
        >
          <SkipForward className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* Active Step & Phase Badge */}
      {current && (
        <div className="flex items-center gap-2 font-mono text-xs tabular-nums">
          <span
            className={`rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase ${
              current.phase === "lbfgs"
                ? "bg-[#34D399]/15 text-[#34D399] ring-1 ring-[#34D399]/35"
                : "bg-[#818CF8]/15 text-[#818CF8] ring-1 ring-[#818CF8]/35"
            }`}
          >
            {current.phase}
          </span>
          <span className="font-semibold text-[#F0F1F5]">
            STEP {current.step.toLocaleString()}
          </span>
          <span className="text-[#5A6070]">/</span>
          <span className="text-[#9499A8]">
            {snapshots[maxIdx]?.step.toLocaleString()}
          </span>
        </div>
      )}

      {/* Scrubber Track with Adam -> L-BFGS Marker */}
      <div className="relative flex flex-1 items-center min-w-[200px] px-1">
        <div className="relative h-2 w-full rounded-full bg-white/10">
          {/* Phase background segments */}
          {lbfgsPct !== null && (
            <>
              <div
                className="absolute inset-y-0 left-0 rounded-l-full bg-[#818CF8]/25"
                style={{ width: `${lbfgsPct}%` }}
              />
              <div
                className="absolute inset-y-0 right-0 rounded-r-full bg-[#34D399]/25"
                style={{ left: `${lbfgsPct}%` }}
              />
              <div
                className="absolute -top-1.5 bottom-0 h-5 w-0.5 bg-[#34D399]"
                style={{ left: `${lbfgsPct}%` }}
                title="Adam → L-BFGS Transition"
              />
            </>
          )}
          {/* Active progress fill */}
          <div
            className="absolute inset-y-0 left-0 rounded-full bg-[#FF6B2C]"
            style={{ width: `${progressPct}%` }}
          />
        </div>
        <input
          type="range"
          min={0}
          max={maxIdx}
          step={1}
          value={activeIndex}
          onChange={(e) => onChangeIndex(Number(e.target.value))}
          className="absolute inset-0 h-full w-full cursor-pointer opacity-0"
          aria-label="Epoch snapshot scrubber"
        />
      </div>

      {/* Live Snapshot Metrics */}
      {current && (
        <div className="hidden items-center gap-3 font-mono text-[11px] tabular-nums lg:flex">
          <span className="text-[#9499A8]">
            L2:{" "}
            <strong className="text-[#F0F1F5]">
              {(current.l2_relative_error * 100).toFixed(2)}%
            </strong>
          </span>
          <span className="text-[#9499A8]">
            LOSS:{" "}
            <strong className="text-[#F0F1F5]">
              {current.loss_total.toExponential(2)}
            </strong>
          </span>
          <span className="text-[#9499A8]">
            WALL:{" "}
            <strong className="text-[#F0F1F5]">{current.elapsed_sec.toFixed(1)}s</strong>
          </span>
        </div>
      )}

      {/* Playback Speed */}
      <div className="flex items-center gap-1 rounded-md border border-white/10 bg-[#050507] p-0.5 font-mono text-[10px]">
        {[
          { label: "0.5×", ms: 260 },
          { label: "1×", ms: 130 },
          { label: "2×", ms: 65 },
        ].map((opt) => (
          <button
            key={opt.label}
            onClick={() => onChangeSpeedMs(opt.ms)}
            className={`rounded px-1.5 py-0.5 transition ${
              speedMs === opt.ms
                ? "bg-white/15 text-[#F0F1F5]"
                : "text-[#9499A8] hover:text-[#F0F1F5]"
            }`}
          >
            {opt.label}
          </button>
        ))}
      </div>
    </div>
  );
}
