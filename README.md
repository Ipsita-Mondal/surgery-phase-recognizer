# Surgery phase recognizer

Recognizing the phase of a laparoscopic surgery from video, and comparing two approaches:

- **EndoNet** (Twinanda et al., 2016): multi-task AlexNet (tool presence + phase) -> linear SVM -> HMM.
- **ResNet-50 + LSTM**: a stronger CNN backbone with a learned recurrent temporal model.

Work in progress.
