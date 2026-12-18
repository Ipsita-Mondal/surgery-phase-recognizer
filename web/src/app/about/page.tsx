export const metadata = { title: "About · Surgery Phase Recognizer" };

export default function About() {
  return (
    <>
      <h1 className="text-2xl font-semibold tracking-tight">About the models</h1>

      <section className="max-w-2xl space-y-2 text-sm leading-relaxed">
        <h2 className="text-lg font-medium">EndoNet</h2>
        <p>
          A re-implementation of Twinanda et al. (2016). An ImageNet-pretrained AlexNet is fine-tuned to
          detect which surgical tools are visible <em>and</em> which phase a frame belongs to. The tool
          confidences are joined to the last hidden layer to form the phase feature. A one-vs-rest linear
          SVM turns features into per-frame phase scores, and an HMM smooths them over time.
        </p>
        <h2 className="pt-3 text-lg font-medium">ResNet-50 + LSTM</h2>
        <p>
          A stronger backbone fine-tuned for phase only, followed by a causal LSTM over the per-frame
          features, so each prediction uses only the past. This follows the two-stage recipe common in
          later work.
        </p>
        <h2 className="pt-3 text-lg font-medium">Evaluation protocol</h2>
        <p>
          Videos are split by video, never by frame. The CNNs are fine-tuned on one set of videos. The
          SVM, HMM and LSTM are then cross-validated on a disjoint set, so none is tested on videos it
          trained on.
        </p>
        <h2 className="pt-3 text-lg font-medium">Known differences from the paper</h2>
        <ul className="list-disc space-y-1 pl-5">
          <li>The temporal model is a flat constrained HMM, not the paper&apos;s two-level hierarchical HMM.</li>
          <li>Training hyperparameters are common defaults; the paper&apos;s values were not available.</li>
          <li>
            Some datasets (for example AutoLaparo) have no frame-level tool labels. EndoNet then trains
            without its tool head and becomes a phase-only AlexNet.
          </li>
        </ul>
        <p className="pt-3 opacity-70">
          This is a research prototype. It is not a medical device and must not be used for clinical decisions.
        </p>
      </section>
    </>
  );
}
