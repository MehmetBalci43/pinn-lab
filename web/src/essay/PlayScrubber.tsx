import { Pause, Play, RotateCcw } from "lucide-react";
import { SnapshotEntry } from "../core/types/experiment";

interface PlayScrubberProps {
  snapshots: SnapshotEntry[];
  index: number;
  onChange: (idx: number) => void;
  playing: boolean;
  onTogglePlay: () => void;
  onReset: () => void;
}

/**
 * Minimal, single-line playback & scrubbing bar for Chapters 3 & 4.
 * Highlights the Adam -> L-BFGS transition with a crisp emerald tick.
 */
export function PlayScrubber({
  snapshots,
  index,
  onChange,
  playing,
  onTogglePlay,
  onReset,
}: PlayScrubberProps) {
  const maxIdx = Math.max(0, snapshots.length - 1);
  const current = snapshots[index] ?? snapshots[0];
  const lbfgsIdx = snapshots.findIndex((s) => s.phase === "lbfgs");
  const lbfgsPct = lbfgsIdx > 0 && maxIdx > 0 ? (lbfgsIdx / maxIdx) * 100 : null;
  const pct = maxIdx > 0 ? (index / maxIdx) * 100 : 0;

  return (
    <div className="mt-5 flex items-center gap-4">
      <button
        onClick={onTogglePlay}
        className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-[#FF6B2C] text-[#09090b] transition hover:brightness-110 active:scale-95"
        aria-label={playing ? "Duraklat" : "Oynat"}
      >
        {playing ? (
          <Pause className="h-4 w-4" />
        ) : (
          <Play className="h-4 w-4 translate-x-0.5" />
        )}
      </button>

      <div className="relative flex flex-1 items-center py-2">
        <div className="relative h-1.5 w-full rounded-full bg-white/10">
          {lbfgsPct !== null && (
            <div
              className="absolute -top-2 h-5 w-0.5 bg-[#34D399]"
              style={{ left: `${lbfgsPct}%` }}
              title="Adam → L-BFGS geçişi"
            />
          )}
          <div
            className="absolute inset-y-0 left-0 rounded-full bg-[#FF6B2C]"
            style={{ width: `${pct}%` }}
          />
        </div>
        <input
          type="range"
          min={0}
          max={maxIdx}
          step={1}
          value={index}
          onChange={(e) => onChange(Number(e.target.value))}
          className="absolute inset-0 h-full w-full cursor-pointer opacity-0"
          aria-label="Eğitim adımı"
        />
      </div>

      {current && (
        <div className="flex shrink-0 items-center gap-2.5 font-mono text-xs tabular-nums">
          <span
            className={`text-[11px] font-semibold uppercase ${
              current.phase === "lbfgs" ? "text-[#34D399]" : "text-zinc-400"
            }`}
          >
            {current.phase}
          </span>
          <span className="text-zinc-200">{current.step.toLocaleString()}</span>
          <span className="text-zinc-600">/ {snapshots[maxIdx]?.step.toLocaleString()}</span>
        </div>
      )}

      <button
        onClick={onReset}
        className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-zinc-500 transition hover:bg-white/5 hover:text-zinc-200"
        title="Başa sar"
      >
        <RotateCcw className="h-3.5 w-3.5" />
      </button>
    </div>
  );
}
