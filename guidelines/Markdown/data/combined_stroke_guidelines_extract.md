# Combined Stroke Guideline Extracts

## 1) 2026 AHA/ASA Guideline for the Early Management of Patients With Acute Ischemic Stroke — tPA Eligibility Extract

---
title: "2026 Guideline for the Early Management of Patients With Acute Ischemic Stroke — tPA Eligibility Extract"
source: "American Heart Association / American Stroke Association (AHA/ASA)"
publication: "Stroke. 2026 Jan 26 (Epub ahead of print); Stroke. 2026;57(8):e316-e436"
doi: "10.1161/STR.0000000000000513"
url: "https://www.ahajournals.org/doi/10.1161/STR.0000000000000513"
extract_scope: "Sections 3.2 (imaging), 4.6.1-4.6.3 (thrombolysis decision-making, agent choice, extended windows), plus contraindication details compiled from secondary clinical summaries (emDocs, Stroke Manual) citing this guideline directly. Partial extract for RAG ingestion, not the full guideline."
last_verified: "2026-08-18"
note_on_sourcing: "Recommendation text below is paraphrased from the guideline's published recommendation statements and COR/LOE summaries as reported in secondary clinical review sources (emdocs.net, stroke-manual.com), since the primary AHA Journals page blocked direct automated fetch. COR/LOE grades are reproduced where available."
---

# Chunk 1: Imaging Requirement Before Thrombolysis

**Source section:** 3.2 Initial, Vascular, and Multimodal Imaging Approaches

Non-contrast CT (NCCT) alone is sufficient to exclude intracranial hemorrhage and to proceed with standard-window IV thrombolysis (IVT). Mild-to-moderate early ischemic changes on NCCT are **not** a contraindication to IVT. Advanced multimodal imaging (CTA, CTP, MRI) should **not** delay IVT in an otherwise-eligible patient. *(AHA/ASA 2026, COR 1 / LOE A)*

Critically for a CAA/microbleed-screening use case: **routine MRI to screen for cerebral microbleeds before deciding on IVT is explicitly not required.** *(AHA/ASA 2026, COR 1 / LOE B-NR)*

For suspected large-vessel occlusion (LVO) presenting within 24 hours of last known well, emergent brain and vascular imaging (CT/CTA or MRI/MRA) should be performed as rapidly as possible for endovascular thrombectomy (EVT) selection. *(AHA/ASA 2026, COR 1)*

# Chunk 2: Thrombolysis Decision-Making — Standard Window

**Source section:** 4.6.1 Thrombolysis Decision-Making

In adult patients with acute ischemic stroke (AIS) eligible for IVT within 4.5 hours of symptom onset, treatment should be initiated as quickly as possible, avoiding delays from additional multimodal neuroimaging such as CTA/MRA or CT/MR perfusion imaging. *(AHA/ASA 2026, COR 1)*

Rapid thrombolytic treatment is emphasized for eligible patients with disabling deficits, regardless of NIHSS score, within the 4.5-hour window, without requiring advanced imaging selection.

# Chunk 3: Choice and Dosing of Thrombolytic Agent

**Source section:** 4.6.2 Choice of Thrombolytic Agent

In adult patients with AIS presenting within 4.5 hours of symptom onset (or last known well) and eligible for IVT, either **tenecteplase** or **alteplase** is recommended to improve functional outcomes. *(AHA/ASA 2026, COR 1)*

- **Tenecteplase:** 0.25 mg/kg body weight IV push (maximum 25 mg).
- **Alteplase:** 0.9 mg/kg body weight (maximum 90 mg), 10% given as bolus, remainder infused over 60 minutes.

This is a change from the prior (2018/2019) guideline, which primarily endorsed alteplase and offered tenecteplase only as an alternative. The 2026 update notes tenecteplase's single-bolus administration as a practical advantage in time-sensitive settings.

# Chunk 4: Extended Time Window Thrombolysis

**Source section:** 4.6.3 Extended Time Windows for Intravenous Thrombolysis

In patients with AIS who have salvageable ischemic penumbra on automated perfusion imaging, and who either (a) wake with stroke symptoms within 9 hours from the midpoint of sleep, or (b) present 4.5–9 hours from last known well, IV thrombolysis may be reasonable to improve functional outcomes. *(AHA/ASA 2026, COR 2a)*

MRI DWI-FLAIR mismatch imaging can also be used to determine extended-window IVT eligibility in patients who wake with symptoms or have unknown time of onset beyond 4.5 hours. *(AHA/ASA 2026, COR 2a)*

# Chunk 5: Cerebral Microbleed Burden and the IVT Decision — Central to the CAA Use Case

**Source:** Compiled from clinical summaries of the 2026 AHA/ASA guideline (stroke-manual.com), citing the guideline's own recommendation.

This is the single most clinically load-bearing recommendation for a CAA/microbleed-focused decision-support tool, and it complicates a naive "microbleeds = automatic tPA exclusion" assumption:

- If cerebral microbleed (CMB) burden is **less than 10, or unknown** (i.e., not yet imaged with a microbleed-sensitive sequence), **IVT can still be administered.** *(AHA/ASA 2026, COR 2a / LOE B-NR)*
- The guideline notes the probability of a patient actually having **more than 10** CMBs is low (roughly 0.6–2.7% of the general stroke-presenting population), which is part of the rationale for **not** recommending routine pre-IVT MRI microbleed screening — screening delays treatment far more often than it changes the decision.
- The clinical concern rises specifically for **high CMB burden (>10)**, particularly with a **lobar-predominant distribution** consistent with probable CAA per Boston criteria (see the ICH-guideline extract, Chunk 2–3) — this is the profile associated with meaningfully elevated hemorrhagic transformation risk after thrombolysis.

**Implication for prompt design:** the RAG system should not treat "any microbleeds present" as a hard contraindication. The decision-relevant threshold is CMB **count** (>10) and **distribution** (lobar-predominant), not mere presence. A single or few incidental microbleeds, or unknown burden, should not by itself block IVT per current guidance.

# Chunk 6: Prior Intracranial Hemorrhage History as a Contraindication

**Source:** Compiled from clinical summaries of the 2026 AHA/ASA guideline (stroke-manual.com).

Most major stroke guidelines, including AHA/ASA, still list **any history of intracranial hemorrhage** (including subarachnoid hemorrhage) as a contraindication to IVT, primarily due to hemorrhage-risk concerns. Large prospective registry data show patients with a prior ICH or SAH history who receive IVT for a new AIS event do carry an increased risk of symptomatic hemorrhage compared with patients without such a history.

Note as an important caveat for the RAG's confidence calibration: the FDA and some other regulators have since **removed** "history of prior ICH" as an absolute labeled contraindication for alteplase, reflecting evolving evidence and practice — so this should be represented as a **relative, risk-elevating factor requiring physician judgment**, not an absolute automatic exclusion, when the RAG output is phrased.

# Chunk 7: Antithrombotic Therapy Is Not, By Itself, a Contraindication

**Source:** Compiled from clinical summaries of the 2026 AHA/ASA guideline (stroke-manual.com).

IVT is **not** contraindicated in patients on single or dual antiplatelet therapy. *(AHA/ASA 2026, COR 1 / LOE B-NR)* Dual antiplatelet therapy is associated with only a modest increase in symptomatic ICH risk and does not significantly worsen overall outcome.

This is relevant background for the synthetic patient cases: an Alzheimer's patient on typical cognitive medications (donepezil, memantine) without antithrombotic/anticoagulant therapy does not carry additional tPA bleeding risk from those medications specifically — the risk driver in this project's scenario is the underlying CAA/microbleed burden, not the dementia medications themselves.

# Metadata Summary (for chunk-level tagging)

| Chunk | Topic | Key entities | COR/LOE |
|---|---|---|---|
| 1 | Imaging requirement before IVT | NCCT, MRI microbleed screening not required | 1/A, 1/B-NR |
| 2 | Standard-window decision-making | 4.5-hour window, disabling deficits | 1 |
| 3 | Agent choice and dosing | tenecteplase, alteplase, dosing | 1 |
| 4 | Extended window thrombolysis | DWI-FLAIR mismatch, wake-up stroke | 2a |
| 5 | CMB burden threshold for IVT decision | >10 CMBs, lobar distribution, Boston criteria link | 2a/B-NR |
| 6 | Prior ICH as contraindication | relative vs absolute contraindication, FDA label change | — |
| 7 | Antiplatelet therapy and IVT | DAPT, not a contraindication | 1/B-NR |

---

## 2) 2022 AHA/ASA Guideline for the Management of Patients With Spontaneous Intracerebral Hemorrhage — CAA-Relevant Extract

---
title: "2022 Guideline for the Management of Patients With Spontaneous Intracerebral Hemorrhage — CAA-Relevant Extract"
source: "American Heart Association / American Stroke Association (AHA/ASA)"
publication: "Stroke. 2022;53:e282-e361"
doi: "10.1161/STR.0000000000000407"
url: "https://www.ahajournals.org/doi/10.1161/STR.0000000000000407"
extract_scope: "Sections 2.1 and 4.2 only — small vessel disease pathophysiology and diagnostic imaging for ICH pathogenesis. This is a partial extract for RAG ingestion, not the full guideline."
last_verified: "2026-08-18"
---

# Chunk 1: Small Vessel Disease Types — CAA vs Arteriolosclerosis

**Source section:** 2.1 Small Vessel Disease Types

Two small vessel pathologies account for the large majority of non-traumatic ("primary") intracerebral hemorrhage: arteriolosclerosis and cerebral amyloid angiopathy (CAA). Each is an age-related process found at moderate-to-severe levels in roughly a third of older individuals studied at autopsy.

**Arteriolosclerosis** (also called lipohyalinosis) thickens the walls of small penetrating arterioles that supply **deep brain territories** — the basal ganglia, thalamus, brainstem, and deep cerebellar nuclei. Its main risk drivers are hypertension, diabetes, and age.

**Cerebral amyloid angiopathy (CAA)** results from beta-amyloid deposition in the walls of small arterioles and capillaries of the leptomeninges, cerebral cortex, and cerebellar hemispheres — collectively the **lobar territories**. Its main risk drivers are age and the APOE ε2/ε4 genotypes.

Each pathology tends to produce hemorrhage in the brain region it favors: arteriolosclerosis in deep territories, CAA in lobar territories.

# Chunk 2: Microbleeds as a Marker of Underlying Small Vessel Disease

**Source section:** 2.1 Small Vessel Disease Types

Cerebral microbleeds are small, usually asymptomatic hemorrhagic lesions detected on sensitive T2*-weighted MRI sequences. They are common in the general population — appearing in more than 20% of individuals over age 60 scanned with sensitive MRI methods — and are far more frequent than clinically overt ICH.

The **location** of microbleeds is diagnostically important:
- Microbleeds from **CAA** cluster in **lobar** locations.
- Microbleeds from **arteriolosclerosis** cluster in **deep** locations, though they can occasionally appear lobar as well.

The presence of multiple **strictly lobar** ICHs, microbleeds, or cortical superficial siderosis (chronic blood breakdown products over the subpial brain surface) has been validated pathologically as part of the **Boston criteria**, used to identify probable CAA-related hemorrhage with reasonably high sensitivity and specificity.

**Note for RAG use:** this guideline references the Boston criteria (citing the original validation study) but does not reproduce the full diagnostic checklist. For the complete Boston Criteria v2.0 category definitions (probable/possible CAA), a supplementary source is needed.

# Chunk 3: Recurrence Risk — CAA vs Non-CAA Hemorrhage

**Source section:** 2.1 Small Vessel Disease Types

The underlying small-vessel pathology has direct treatment implications because it creates a hemorrhage-prone environment in which any antithrombotic or thrombolytic exposure carries elevated bleeding risk. Critically, CAA-related and arteriolosclerosis-related hemorrhage do not carry the same recurrence risk:

- **CAA-related ICH (per Boston criteria):** pooled recurrent ICH rate of approximately **7.39% per year**.
- **Non-CAA-related ICH:** pooled recurrent ICH rate of approximately **1.11% per year**.

This roughly seven-fold difference is the central clinical justification for treating CAA-flagged patients as a materially higher hemorrhage-risk group than other ICH/stroke patients — the same small-vessel fragility that produces microbleeds also predisposes to future bleeding events, which is directly relevant when weighing thrombolytic (tPA) administration in a patient with imaging evidence of probable CAA.

Note also that the small vessel pathologies underlying ICH (arteriolosclerosis and CAA) are separately associated with *increased* risk of ischemic stroke as well — meaning the same patient population carries elevated risk on both sides of the tPA risk-benefit decision, which is exactly what makes the differential diagnosis clinically difficult.

# Chunk 4: Diagnostic Imaging for Underlying Vessel Pathology (CAA Workup)

**Source section:** 4.2 Diagnostic Assessment for ICH Pathogenesis

For patients without evidence of a macrovascular hemorrhage cause (aneurysm, AVM, dural fistula, venous thrombosis) on CTA or MRA, MRI is used to search for markers of an underlying small-vessel process such as CAA, deep perforating vasculopathy, cavernous malformation, or malignancy.

Blood-sensitive **T2\*-weighted sequences** should be included in the MRI protocol specifically to detect brain microbleeds or cortical superficial siderosis, since these findings inform both the classification of the underlying vessel disease and prognostication of future ICH risk. Some three-dimensional susceptibility-sensitive sequences (susceptibility-weighted imaging / susceptibility-weighted angiography, i.e. **SWI**) are particularly sensitive to these chronic hemorrhagic lesions — this is the imaging sequence most relevant to a microbleed-detection CV pipeline.

Contrast-enhanced T1-weighted MRI is included separately to exclude an underlying neoplasm or other mass lesion.

Non-contrast CT can also show ICH features suggestive of CAA, such as subarachnoid extension of the hemorrhage or "finger-like" projections of blood along cortical sulci, though these are less sensitive than MRI-based markers.

# Metadata Summary (for chunk-level tagging)

| Chunk | Topic | Key entities |
|---|---|---|
| 1 | CAA vs arteriolosclerosis pathophysiology | CAA, arteriolosclerosis, lobar territory, deep territory, APOE |
| 2 | Microbleeds as CAA marker | cerebral microbleeds, T2*, lobar distribution, Boston criteria (referenced only) |
| 3 | Recurrence risk stratification | 7.39%/yr CAA-ICH, 1.11%/yr non-CAA-ICH, hemorrhage-prone environment |
| 4 | Imaging protocol for CAA workup | SWI, T2*, cortical superficial siderosis, contrast-enhanced T1 |
