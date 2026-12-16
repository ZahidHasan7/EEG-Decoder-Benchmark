# Architecture

```mermaid
flowchart TD
    A[MOABB BNCI2014_001] --> B[Shared preprocessing]
    B --> C[Validated epochs and metadata]
    C --> D[Within-session splitter]
    C --> E[LOSO splitter]
    D --> F[CSP + LDA]
    D --> G[Tangent space + Logistic Regression]
    D --> H[EEGNet]
    E --> F
    E --> G
    E --> H
    E --> I[Euclidean Alignment: calibration protocol only]
    I --> F
    I --> G
    I --> H
    F --> J[Per-trial predictions and metrics]
    G --> J
    H --> J
    J --> K[Participant-level statistics]
    K --> L[Figures and research report]
    J --> M[Run manifests and CSV tables]
```

The within-session and cross-subject splitters are separate by design. EA is a transformation applied to decoder inputs, not an independent classifier. Target labels are not passed into the alignment code.
