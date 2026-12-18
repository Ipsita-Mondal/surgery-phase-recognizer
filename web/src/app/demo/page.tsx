import DataBanner from "@/components/DataBanner";
import { report } from "@/lib/report";
import DemoClient from "./DemoClient";

export const metadata = { title: "Demo · Surgery Phase Recognizer" };

export default function Demo() {
  return (
    <>
      <h1 className="text-2xl font-semibold tracking-tight">Scrub through a video</h1>
      <DataBanner />
      <p className="max-w-2xl text-sm opacity-80">
        Each bar is the phase over time. The top bar is the ground truth; the others are each model&apos;s
        predictions on the same held-out video. Drag the slider to see what each model says at a given
        moment, and whether it agrees with the truth.
      </p>
      <DemoClient report={report} />
    </>
  );
}
