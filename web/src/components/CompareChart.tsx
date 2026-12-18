"use client";

import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

export type CompareRow = { name: string; accuracy: number; precision: number; recall: number };

export default function CompareChart({ rows }: { rows: CompareRow[] }) {
  return (
    <div className="h-80 w-full">
      <ResponsiveContainer>
        <BarChart data={rows} margin={{ top: 8, right: 8, bottom: 48, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
          <XAxis dataKey="name" interval={0} angle={-20} textAnchor="end" tick={{ fontSize: 11 }} />
          <YAxis domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} />
          <Tooltip formatter={(v) => `${(Number(v) * 100).toFixed(1)}%`} />
          <Legend verticalAlign="top" />
          <Bar dataKey="accuracy" fill="#4e79a7" />
          <Bar dataKey="precision" fill="#f28e2b" />
          <Bar dataKey="recall" fill="#59a14f" />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
