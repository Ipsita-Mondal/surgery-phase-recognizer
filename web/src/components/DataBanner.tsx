import { report } from "@/lib/report";

/** Warns whenever the displayed numbers come from synthetic data rather than real surgery. */
export default function DataBanner() {
  if (!report.meta.synthetic) return null;
  return (
    <div role="note" className="rounded-lg border border-amber-500/50 bg-amber-500/10 px-4 py-3 text-sm">
      <strong>Demo data.</strong> These results come from a generated toy dataset (coloured
      backgrounds and squares), not real surgical video. They show that the pipeline runs end to
      end, not how well either model recognises real surgery.
    </div>
  );
}
