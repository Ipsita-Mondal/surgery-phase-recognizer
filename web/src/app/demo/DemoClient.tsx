"use client";

import { useState } from "react";
import PhaseTimeline from "@/components/PhaseTimeline";
import type { Report } from "@/lib/types";

const ROWS = [
  { key: "labels", label: "Ground truth" },
  { key: "endonet_hmm_online", label: "EndoNet · SVM + HMM (online)" },
  { key: "endonet_hmm_offline", label: "EndoNet · SVM + HMM (offline)" },
  { key: "resnet_frame", label: "ResNet-50 · frame only" },
  { key: "resnet_lstm", label: "ResNet-50 + LSTM (online)" },
];

export default function DemoClient({ report }: { report: Report }) {
  const names = Object.keys(report.videos);
  const [video, setVideo] = useState(names[0]);
  const v = report.videos[video];
  const rows = ROWS.map((r) => ({
    key: r.key,
    label: r.label,
    seq: r.key === "labels" ? v.labels : v.preds[r.key],
  }));

  return (
    <div className="space-y-4">
      <label className="block text-sm">
        Held-out video{" "}
        <select
          value={video}
          onChange={(e) => setVideo(e.target.value)}
          className="ml-2 rounded border border-black/20 bg-transparent px-2 py-1 dark:border-white/25"
        >
          {names.map((n) => (
            <option key={n} value={n}>
              {n}
            </option>
          ))}
        </select>
      </label>
      <PhaseTimeline key={video} phases={report.phases} rows={rows} tools={report.tools} toolProb={v.tool_prob} />
    </div>
  );
}
