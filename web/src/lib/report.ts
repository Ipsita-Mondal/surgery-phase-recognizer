import data from "@/data/report.json";
import type { Report } from "./types";

export const report = data as unknown as Report;

/** Variants shown in comparisons, with the model family and whether they are causal (online). */
export const VARIANTS = [
  { key: "endonet_svm", metric: ["endonet", "svm"], label: "EndoNet · SVM only", family: "EndoNet", online: true },
  { key: "endonet_hmm_online", metric: ["endonet", "hmm_online"], label: "EndoNet · SVM + HMM (online)", family: "EndoNet", online: true },
  { key: "endonet_hmm_offline", metric: ["endonet", "hmm_offline"], label: "EndoNet · SVM + HMM (offline)", family: "EndoNet", online: false },
  { key: "resnet_frame", metric: ["resnet_lstm", "frame"], label: "ResNet-50 · frame only", family: "ResNet-50", online: true },
  { key: "resnet_lstm", metric: ["resnet_lstm", "lstm"], label: "ResNet-50 + LSTM (online)", family: "ResNet-50", online: true },
] as const;

export function metricsFor(v: (typeof VARIANTS)[number]) {
  const [model, k] = v.metric;
  return report.models[model].metrics[k];
}
