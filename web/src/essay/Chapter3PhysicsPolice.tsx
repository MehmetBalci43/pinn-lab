import { useEffect, useState } from "react";
import { ShieldAlert, ShieldCheck } from "lucide-react";
import { LoadedExperiment } from "../core/types/experiment";
import { EssayPlot1D } from "./EssayPlot1D";
import { PlayScrubber } from "./PlayScrubber";

interface Chapter3Props {
  noisyExperiment: LoadedExperiment;
  noPhysicsExperiment?: LoadedExperiment;
  isActive: boolean;
}

/**
 * Bölüm 05: Fizik Polisliği — Fizik AÇIK (PINN) vs. Fizik KAPALI (Sıradan NN)
 * Lets the user toggle physics ON/OFF on 10% noisy data to experience why
 * PDE regularization prevents overfitting and enables inverse discovery.
 */
export function Chapter3PhysicsPolice({
  noisyExperiment,
  noPhysicsExperiment,
  isActive,
}: Chapter3Props) {
  const [physicsOn, setPhysicsOn] = useState(true);
  const activeExp = !physicsOn && noPhysicsExperiment ? noPhysicsExperiment : noisyExperiment;
  const snapshots = activeExp.bundle.binary.snapshots;

  const [idx, setIdx] = useState(0);
  const [playing, setPlaying] = useState(false);

  // Keep scrubber index clamped when toggling between PINN and Pure NN
  const safeIdx = Math.min(idx, Math.max(0, snapshots.length - 1));

  useEffect(() => {
    if (!isActive) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.code === "Space" && e.target === document.body) {
        e.preventDefault();
        setPlaying((p) => !p);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [isActive]);

  useEffect(() => {
    if (!playing || !isActive) return;
    const maxIdx = snapshots.length - 1;
    const id = window.setInterval(() => {
      setIdx((prev) => {
        if (prev >= maxIdx) {
          setPlaying(false);
          return maxIdx;
        }
        return prev + 1;
      });
    }, 110);
    return () => window.clearInterval(id);
  }, [playing, isActive, snapshots.length]);

  const snap = snapshots[safeIdx] ?? snapshots[0];

  return (
    <div className="flex flex-col">
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div className="max-w-2xl">
          <div className="font-mono text-xs tracking-[0.16em] text-[#FF6B2C] uppercase">
            Bölüm 05
          </div>
          <h1 className="mt-2 text-2xl font-semibold tracking-tight text-zinc-100 sm:text-3xl">
            Fizik Polisliği: PINN vs. Sıradan Sinir Ağı
          </h1>
          <p className="mt-3 text-base leading-relaxed text-zinc-400">
            {physicsOn
              ? "Fizik AÇIK (λ_PDE = 10): Ağ %10 gürültülü sensörleri körü körüne ezberleyemez; ısı denklemi eğriyi pürüzsüz gerçeğe zorlar."
              : "Fizik KAPALI (λ_PDE = 0): Sıradan yapay sinir ağı sadece gürültülü noktalara uymaya çalışır — sınırda sapıtır ve α, q_w hiç keşfedilemez!"}
          </p>
        </div>

        {/* High-impact Physics ON / OFF Toggle */}
        {noPhysicsExperiment && (
          <div className="flex items-center gap-1 rounded-full border border-white/10 bg-white/[0.03] p-1 font-mono text-xs">
            <button
              onClick={() => {
                setPhysicsOn(true);
                setPlaying(false);
              }}
              className={`flex items-center gap-1.5 rounded-full px-3.5 py-1.5 transition ${
                physicsOn
                  ? "bg-[#34D399]/15 font-semibold text-[#34D399] ring-1 ring-[#34D399]/50"
                  : "text-zinc-400 hover:text-zinc-200"
              }`}
            >
              <ShieldCheck className="h-3.5 w-3.5" />
              Fizik AÇIK (PINN)
            </button>
            <button
              onClick={() => {
                setPhysicsOn(false);
                setPlaying(false);
                // Jump to end so overfitting is immediately obvious
                setIdx(noPhysicsExperiment.bundle.binary.snapshots.length - 1);
              }}
              className={`flex items-center gap-1.5 rounded-full px-3.5 py-1.5 transition ${
                !physicsOn
                  ? "bg-rose-500/15 font-semibold text-rose-400 ring-1 ring-rose-500/50"
                  : "text-zinc-400 hover:text-zinc-200"
              }`}
            >
              <ShieldAlert className="h-3.5 w-3.5" />
              Fizik KAPALI (NN)
            </button>
          </div>
        )}
      </div>

      <EssayPlot1D
        experiment={activeExp}
        snapshotIndex={safeIdx}
        timeSeconds={2100}
        caption={
          physicsOn
            ? `PINN · Alan L₂ Hatası: %${(snap.l2_relative_error * 100).toFixed(2)}`
            : `Sıradan NN (Fiziksiz) · Alan L₂ Hatası: %${(snap.l2_relative_error * 100).toFixed(2)} · α = ?, q_w = ?`
        }
      />

      <PlayScrubber
        snapshots={snapshots}
        index={safeIdx}
        onChange={(next) => {
          setPlaying(false);
          setIdx(next);
        }}
        playing={playing}
        onTogglePlay={() => {
          if (safeIdx >= snapshots.length - 1) setIdx(0);
          setPlaying((p) => !p);
        }}
        onReset={() => {
          setPlaying(false);
          setIdx(0);
        }}
      />
    </div>
  );
}
