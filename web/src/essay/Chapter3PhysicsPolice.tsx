import { useEffect, useState } from "react";
import { LoadedExperiment } from "../core/types/experiment";
import { EssayPlot1D } from "./EssayPlot1D";
import { PlayScrubber } from "./PlayScrubber";

interface Chapter3Props {
  noisyExperiment: LoadedExperiment;
  isActive: boolean;
}

/**
 * Bölüm 3: Fizik Polisliği (PINN Nasıl Öğreniyor?)
 * Single large 1D plot + ONE sleek Play/Scrub bar showing the orange PINN curve
 * bending through 10% noise to lock onto the exact solution.
 */
export function Chapter3PhysicsPolice({ noisyExperiment, isActive }: Chapter3Props) {
  const snapshots = noisyExperiment.bundle.binary.snapshots;
  const [idx, setIdx] = useState(0);
  const [playing, setPlaying] = useState(false);

  // Spacebar toggles play/pause while on this chapter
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

  const snap = snapshots[idx] ?? snapshots[0];

  return (
    <div className="flex flex-col">
      <div className="mb-8 max-w-2xl">
        <div className="font-mono text-xs tracking-[0.16em] text-[#FF6B2C] uppercase">
          Bölüm 05
        </div>
        <h1 className="mt-2 text-2xl font-semibold tracking-tight text-zinc-100 sm:text-3xl">
          Fizik Polisliği: PINN Nasıl Öğreniyor?
        </h1>
        <p className="mt-3 text-base leading-relaxed text-zinc-400">
          Yapay sinir ağına sadece sensörlere uymasını değil, her noktada ısı
          denklemine uymasını (AutoDiff Residual) zorunlu kılıyoruz. İzle:
        </p>
      </div>

      <EssayPlot1D
        experiment={noisyExperiment}
        snapshotIndex={idx}
        timeSeconds={2100}
        caption={`Alan L₂ Hatası: %${(snap.l2_relative_error * 100).toFixed(2)}`}
      />

      <PlayScrubber
        snapshots={snapshots}
        index={idx}
        onChange={(next) => {
          setPlaying(false);
          setIdx(next);
        }}
        playing={playing}
        onTogglePlay={() => {
          if (idx >= snapshots.length - 1) setIdx(0);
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
