"""Label sets per dataset. Index in each list = class id. Verify against your annotation files."""
from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    phases: tuple
    tools: tuple  # empty when the dataset has no frame-level tool labels


CHOLEC80 = DatasetSpec(
    "cholec80",
    ("Preparation", "CalotTriangleDissection", "ClippingCutting", "GallbladderDissection",
     "GallbladderPackaging", "CleaningCoagulation", "GallbladderRetraction"),
    ("Grasper", "Bipolar", "Hook", "Scissors", "Clipper", "Irrigator", "SpecimenBag"),
)

# Phase names from the AutoLaparo project page. It has no frame-level tool-presence labels.
AUTOLAPARO = DatasetSpec(
    "autolaparo",
    ("Preparation", "DividingLigamentAndPeritoneum", "DividingUterineVesselsAndLigament",
     "TransectingTheVagina", "SpecimenRemoval", "Suturing", "Washing"),
    (),
)

# Toy data used for smoke tests and the demo dashboard. Not real surgery.
SYNTHETIC = DatasetSpec(
    "synthetic",
    tuple(f"Phase{i + 1}" for i in range(7)),
    tuple(f"Tool{i + 1}" for i in range(7)),
)

DATASETS = {d.name: d for d in (CHOLEC80, AUTOLAPARO, SYNTHETIC)}
