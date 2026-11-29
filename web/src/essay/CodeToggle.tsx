import { useState } from "react";
import { Code2, ChevronDown, ChevronUp } from "lucide-react";

interface CodeToggleProps {
  title: string;
  filename: string;
  code: string;
  defaultOpen?: boolean;
}

/**
 * Minimal, unobtrusive collapsible PyTorch code snippet matching #09090b aesthetic.
 * Keeps the main visual essay calm while letting learners inspect the exact implementation.
 */
export function CodeToggle({
  title,
  filename,
  code,
  defaultOpen = false,
}: CodeToggleProps) {
  const [open, setOpen] = useState(defaultOpen);

  return (
    <div className="mt-6">
      <button
        onClick={() => setOpen((o) => !o)}
        className="inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/[0.03] px-3.5 py-1.5 font-mono text-xs text-zinc-300 transition hover:border-white/25 hover:text-zinc-100"
      >
        <Code2 className="h-3.5 w-3.5 text-[#FF6B2C]" />
        <span>{title}</span>
        <span className="text-zinc-500">· {filename}</span>
        {open ? (
          <ChevronUp className="h-3.5 w-3.5 text-zinc-500" />
        ) : (
          <ChevronDown className="h-3.5 w-3.5 text-zinc-500" />
        )}
      </button>

      {open && (
        <div className="mt-3 overflow-x-auto rounded-lg border border-white/10 bg-[#0d0d11] p-4">
          <pre className="font-mono text-[12px] leading-relaxed text-zinc-300">
            <code>{code.trim()}</code>
          </pre>
        </div>
      )}
    </div>
  );
}
