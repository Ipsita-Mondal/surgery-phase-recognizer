"use client";

import { useMemo, useState } from "react";
import { PHASE_COLORS, prettyPhase } from "@/lib/phases";

type Row = { key: string; label: string; seq: number[] };

function runs(seq: number[]) {
  const out: { phase: number; len: number }[] = [];
  for (const p of seq) {
    if (out.length && out[out.length - 1].phase === p) out[out.length - 1].len++;
    else out.push({ phase: p, len: 1 });
  }
  return out;
}

export default function PhaseTimeline({
  phases,
  rows,
  tools,
  toolProb,
}: {
  phases: string[];
  rows: Row[];
  tools: string[];
  toolProb?: number[][];
}) {
  const n = rows[0].seq.length;
  const [t, setT] = useState(0);
  const segs = useMemo(() => rows.map((r) => runs(r.seq)), [rows]);
  const truth = rows[0].seq[t];

  return (
    <div className="space-y-4">
      <div className="space-y-3">
        {rows.map((r, i) => (
          <div key={r.key}>
            <div className="mb-1 flex justify-between text-xs">
              <span className="font-medium">{r.label}</span>
              <span className="opacity-70">
                {prettyPhase(phases[r.seq[t]])}
                {i > 0 && (r.seq[t] === truth ? " ✓" : " ✗")}
              </span>
            </div>
            <div className="relative flex h-6 overflow-hidden rounded">
              {segs[i].map((s, j) => (
                <div
                  key={j}
                  title={`${prettyPhase(phases[s.phase])} (${s.len} frames)`}
                  style={{ width: `${(s.len / n) * 100}%`, background: PHASE_COLORS[s.phase % 7] }}
                />
              ))}
              <div className="absolute top-0 h-full w-0.5 bg-black dark:bg-white" style={{ left: `${(t / (n - 1)) * 100}%` }} />
            </div>
          </div>
        ))}
      </div>

      <label className="block text-xs">
        Time: frame {t + 1} of {n}
        <input
          type="range"
          min={0}
          max={n - 1}
          value={t}
          onChange={(e) => setT(Number(e.target.value))}
          className="mt-1 w-full"
          aria-label="Frame position"
        />
      </label>

      <div className="flex flex-wrap gap-3 text-xs">
        {phases.map((p, i) => (
          <span key={p} className="flex items-center gap-1">
            <span className="inline-block h-3 w-3 rounded-sm" style={{ background: PHASE_COLORS[i % 7] }} />
            {prettyPhase(p)}
          </span>
        ))}
      </div>

      {toolProb && (
        <div>
          <div className="mb-1 text-xs font-medium">EndoNet tool-presence confidence at this frame</div>
          <div className="grid grid-cols-1 gap-1 sm:grid-cols-2">
            {tools.map((name, i) => (
              <div key={name} className="flex items-center gap-2 text-xs">
                <span className="w-20 shrink-0">{name}</span>
                <div className="h-2 flex-1 rounded bg-black/10 dark:bg-white/15">
                  <div className="h-2 rounded bg-sky-500" style={{ width: `${(toolProb[t]?.[i] ?? 0) * 100}%` }} />
                </div>
                <span className="w-10 text-right tabular-nums">{Math.round((toolProb[t]?.[i] ?? 0) * 100)}%</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
