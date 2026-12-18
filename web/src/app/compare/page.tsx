import DataBanner from "@/components/DataBanner";
import CompareChart from "@/components/CompareChart";
import PerPhaseChart from "@/components/PerPhaseChart";
import { metricsFor, report, VARIANTS } from "@/lib/report";
import { pct, prettyPhase } from "@/lib/phases";

export const metadata = { title: "Compare models · Surgery Phase Recognizer" };

export default function Compare() {
  const rows = VARIANTS.map((v) => ({ v, m: metricsFor(v) }));
  const chartRows = rows.map(({ v, m }) => ({
    name: v.label.replace("EndoNet · ", "").replace("ResNet-50 ", "R50 "),
    accuracy: m.accuracy,
    precision: m.precision,
    recall: m.recall,
  }));
  const endo = metricsFor(VARIANTS.find((v) => v.key === "endonet_hmm_online")!);
  const res = metricsFor(VARIANTS.find((v) => v.key === "resnet_lstm")!);
  const perPhase = report.phases.map((p, i) => ({
    phase: prettyPhase(p),
    endonet: endo.per_phase_recall[i],
    resnet: res.per_phase_recall[i],
  }));
  const toolAP = report.models.endonet.tool_ap;

  return (
    <>
      <h1 className="text-2xl font-semibold tracking-tight">Model comparison</h1>
      <DataBanner />

      <section className="space-y-2">
        <h2 className="text-lg font-medium">All variants</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="text-left text-xs uppercase tracking-wide opacity-60">
              <tr>
                <th className="py-2 pr-4">Variant</th>
                <th className="pr-4">Uses future frames</th>
                <th className="pr-4 text-right">Accuracy</th>
                <th className="pr-4 text-right">Precision</th>
                <th className="text-right">Recall</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(({ v, m }) => (
                <tr key={v.key} className="border-t border-black/10 dark:border-white/15">
                  <td className="py-2 pr-4">{v.label}</td>
                  <td className="pr-4">{v.online ? "no" : "yes"}</td>
                  <td className="pr-4 text-right tabular-nums">{pct(m.accuracy)}</td>
                  <td className="pr-4 text-right tabular-nums">{pct(m.precision)}</td>
                  <td className="text-right tabular-nums">{pct(m.recall)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="text-xs opacity-60">
          Compare like with like: the LSTM is causal, so its fair counterpart is EndoNet&apos;s{" "}
          <em>online</em> row. The offline Viterbi row sees the whole video and cannot run live.
        </p>
      </section>

      <section className="space-y-2">
        <h2 className="text-lg font-medium">Overall metrics</h2>
        <CompareChart rows={chartRows} />
      </section>

      <section className="space-y-2">
        <h2 className="text-lg font-medium">Per-phase recall</h2>
        <PerPhaseChart rows={perPhase} endoLabel="EndoNet (online)" resLabel="ResNet-50 + LSTM" />
      </section>

      {toolAP && (
        <section className="space-y-2">
          <h2 className="text-lg font-medium">EndoNet tool detection (average precision)</h2>
          <ul className="grid gap-1 text-sm sm:grid-cols-2">
            {Object.entries(toolAP).map(([k, v]) => (
              <li key={k} className="flex justify-between border-b border-black/10 py-1 dark:border-white/15">
                <span>{k === "MEAN" ? "Mean" : k}</span>
                <span className="tabular-nums">{pct(v)}</span>
              </li>
            ))}
          </ul>
          <p className="text-xs opacity-60">The ResNet-50 model has no tool head, so it has no tool-detection score.</p>
        </section>
      )}
    </>
  );
}
