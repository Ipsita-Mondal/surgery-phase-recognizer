// Seven distinguishable, colour-blind-friendly colours for phases (index = class id).
export const PHASE_COLORS = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#b07aa1", "#76b7b2", "#edc948"];

/** "CalotTriangleDissection" -> "Calot Triangle Dissection" */
export function prettyPhase(name: string) {
  return name.replace(/([a-z])([A-Z])/g, "$1 $2");
}

export const pct = (x: number, d = 1) => `${(x * 100).toFixed(d)}%`;
