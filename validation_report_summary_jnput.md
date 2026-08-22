# ACTUAL MODEL INFERENCE VALIDATION — 6 PATIENT COHORT

## A/B/C: Summary
- **Total Attempted Inferences:** 10
- **Passed:** 10
- **Failed:** 0

## D: Patient/Model Matrix
| Patient | Alzheimer | Stroke | Hemorrhage |
|---------|-----------|--------|------------|
| P001 | PASS | PASS | N/A |
| P002 | PASS | N/A | PASS |
| P003 | PASS | N/A | N/A |
| P004 | PASS | N/A | PASS |
| P005 | PASS | PASS | N/A |
| P006 | PASS | N/A | N/A |

## E/F: Detailed Outputs (Key Metrics)

### P001
- **ALZHEIMER:** PASS 
  - Hippocampus: 6.25 mL | Brain: 1540.08 mL | Ventricles: 106.16 mL
- **STROKE:** PASS 
  - Lesion Detected: True | Lesion Volume: 17.096 mL | Components: 8 | Affected Slices: 10
  - Bounding Box: `{"x_min": 133, "x_max": 174, "y_min": 35, "y_max": 169, "z_min": 4, "z_max": 23}`

### P002
- **ALZHEIMER:** PASS 
  - Hippocampus: 5.89 mL | Brain: 1329.91 mL | Ventricles: 78.83 mL
- **HEMORRHAGE:** PASS 
  - Analyzed Slices: 31 | Positive Slices: 12
  - Dominant Subtype: Intraparenchymal | Highest Confidence: 99.37% (Slice 22)

### P003
- **ALZHEIMER:** PASS 
  - Hippocampus: 6.36 mL | Brain: 1386.21 mL | Ventricles: 48.42 mL

### P004
- **ALZHEIMER:** PASS 
  - Hippocampus: 7.27 mL | Brain: 1296.89 mL | Ventricles: 85.88 mL
- **HEMORRHAGE:** PASS 
  - Analyzed Slices: 33 | Positive Slices: 3
  - Dominant Subtype: Subdural | Highest Confidence: 64.10% (Slice 20)

### P005
- **ALZHEIMER:** PASS 
  - Hippocampus: 7.27 mL | Brain: 1295.22 mL | Ventricles: 82.08 mL
- **STROKE:** PASS 
  - Lesion Detected: True | Lesion Volume: 52.01 mL | Components: 20 | Affected Slices: 15
  - Bounding Box: `{"x_min": 58, "x_max": 118, "y_min": 61, "y_max": 178, "z_min": 6, "z_max": 20}`

### P006
- **ALZHEIMER:** PASS 
  - Hippocampus: 5.95 mL | Brain: 1782.02 mL | Ventricles: 105.64 mL

## G: Confirmations
- [x] Current imaging is being used.
- [x] Historical imaging was NOT used as current input.
- [x] No model weights changed.
- [x] No retraining occurred.
- [x] No RAG was used.
- [x] No fake outputs were generated.
