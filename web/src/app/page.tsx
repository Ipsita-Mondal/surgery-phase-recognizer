import Link from "next/link";
import DataBanner from "@/components/DataBanner";
import MetricCard from "@/components/MetricCard";
import { metricsFor, report, VARIANTS } from "@/lib/report";
import { pct } from "@/lib/phases";

export default function Home() {
  const endo = metricsFor(VARIANTS.find((v) => v.key === "endonet_hmm_online")!);
  const lstm = metricsFor(VARIANTS.find((v) => v.key === "resnet_lstm")!);
  const toolAP = report.models.endonet.tool_ap?.MEAN;

  return (
    <>
      <section className="space-y-3">
        <h1 className="text-3xl font-semibold tracking-tight">Which phase of the surgery is this?</h1>
        <p className="max-w-2xl opacity-80">
          A research project that recognises the phase of a laparoscopic operation from video, and
          compares two approaches: <strong>EndoNet</strong> (a multi-task CNN that also detects surgical
          tools, followed by an SVM and a hidden Markov model) and a modern{" "}
          <strong>ResNet-50 + LSTM</strong>.
        </p>
      </section>

      <DataBanner />

      <section className="grid gap-4 sm:grid-cols-3">
        <MetricCard label="EndoNet · online accuracy" value={pct(endo.accuracy)} hint="SVM + HMM, past frames only" />
        <MetricCard label="ResNet-50 + LSTM · online accuracy" value={pct(lstm.accuracy)} hint="causal LSTM, past frames only" />
        <MetricCard label="EndoNet tool detection" value={toolAP != null ? pct(toolAP) : "n/a"} hint="mean average precision" />
      </section>

      <section className="flex flex-wrap gap-3">
        <Link href="/compare" className="rounded-lg bg-foreground px-4 py-2 text-sm text-background">
          Compare the models
        </Link>
        <Link href="/demo" className="rounded-lg border border-black/20 px-4 py-2 text-sm dark:border-white/25">
          Scrub through a video
        </Link>
      </section>

      <section className="text-sm opacity-70">
        Evaluated on {report.meta.n_eval_videos} held-out videos with {report.meta.folds}-fold
        cross-validation; CNNs fine-tuned on {report.meta.n_finetune_videos} separate videos.
      </section>
    </>
  );
}
