"use client";

import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

export type PhaseRow = { phase: string; endonet: number; resnet: number };

export default function PerPhaseChart({ rows, endoLabel, resLabel }: { rows: PhaseRow[]; endoLabel: string; resLabel: string }) {
  return (
    <div className="h-72 w-full">
      <ResponsiveContainer>
        <BarChart data={rows} margin={{ top: 8, right: 8, bottom: 48, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
          <XAxis dataKey="phase" interval={0} angle={-20} textAnchor="end" tick={{ fontSize: 11 }} />
          <YAxis domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} />
          <Tooltip formatter={(v) => `${(Number(v) * 100).toFixed(1)}%`} />
          <Legend verticalAlign="top" />
          <Bar dataKey="endonet" name={endoLabel} fill="#4e79a7" />
          <Bar dataKey="resnet" name={resLabel} fill="#e15759" />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
