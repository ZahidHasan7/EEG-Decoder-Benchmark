# Data dictionary

| Field | Meaning |
|---|---|
| `X` | float32 EEG epochs, trials × channels × samples, microvolts |
| `y` | integer class labels in configured class order |
| `subject` | MOABB participant identifier |
| `session` | recording session identifier |
| `run` | run identifier within session |
| `trial_id` | stable subject/session/run/trial identifier |
| `sfreq` | epoch sampling frequency in Hz |
| `protocol` | within-session, source-only LOSO, or calibration-aware LOSO |
| `alignment` | none or Euclidean Alignment |
| `seed` | experiment random seed |
