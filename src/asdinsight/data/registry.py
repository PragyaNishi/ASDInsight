"""Dataset registry documenting cohort scope, label limits, and confounding risks."""

from __future__ import annotations

from asdinsight.schemas import DatasetLimitMetadata, DatasetSourceName

DATASET_LIMITS_REGISTRY: dict[DatasetSourceName, DatasetLimitMetadata] = {
    "MMASD": DatasetLimitMetadata(
        source="MMASD",
        cohort_scope="Children with ASD performing structured motor/therapy activities (no TD control group in standard release).",
        diagnosis_label_scope="Action/activity labels and optional ADOS-2 clinical severity scores; not a case-control diagnostic benchmark.",
        age_range_notes="Pediatric therapy cohort (approx. 5-12 years); verify release manifest for exact age metadata.",
        recording_notes="Fixed clinic/therapy camera viewpoints with 2D/3D OpenPose skeleton exports.",
        known_limitations=[
            "Absence of matched neurotypical controls requires careful framing (severity/action vs diagnostic binary labels).",
            "Activity protocol differences can confound kinematic energy across tasks.",
        ],
        requires_dua=True,
    ),
    "SSBD": DatasetLimitMetadata(
        source="SSBD",
        cohort_scope="In-the-wild public web video clips annotated for self-stimulatory behaviors (ArmFlapping, HeadBanging, Spinning).",
        diagnosis_label_scope="Behavior-category annotations only; lacks verified clinical ASD diagnosis or ADOS ground truth.",
        age_range_notes="Mixed pediatric ages; unstandardized participant metadata.",
        recording_notes="Unconstrained handheld/webcam backgrounds, variable FPS, occlusion, and camera motion.",
        known_limitations=[
            "Behavior-level labels do not confirm clinical diagnosis.",
            "Uploader/video-level grouping is required to prevent clip-level leakage.",
        ],
        requires_dua=True,
    ),
    "ChildPlay_Gaze": DatasetLimitMetadata(
        source="ChildPlay_Gaze",
        cohort_scope="Naturalistic child-adult free-play recordings annotated for gaze direction and attention targets.",
        diagnosis_label_scope="Gaze/attention benchmark labels only; not an ASD clinical cohort.",
        age_range_notes="Young children in play interactions.",
        recording_notes="Multi-camera or room-view naturalistic play; variable head angles and occlusions.",
        known_limitations=[
            "Cannot be used directly as ASD vs non-ASD diagnostic ground truth.",
            "Useful primarily for validating gaze-cone/head-pose proxy alignment (E2).",
        ],
        requires_dua=True,
    ),
    "DREAM": DatasetLimitMetadata(
        source="DREAM",
        cohort_scope="Children with ASD in robot-enhanced therapy sessions with synchronized Kinect skeletons, head pose, gaze, and ADOS metadata.",
        diagnosis_label_scope="Longitudinal ASD therapy sessions with ADOS scores; lacks large matched TD cohort in standard subsets.",
        age_range_notes="Early-to-mid childhood ASD therapy cohort (approx. 3-7 years).",
        recording_notes="Structured clinical room with multi-sensor Kinect v2 3D upper-body joints and gaze vectors.",
        known_limitations=[
            "Repeated sessions per child create high leakage risk if split by session instead of participant ID.",
            "Robot-interaction camera geometry differs from ordinary home webcam videos.",
        ],
        requires_dua=True,
    ),
    "MMDB_RTN": DatasetLimitMetadata(
        source="MMDB_RTN",
        cohort_scope="Multimodal dyadic social interaction / Rapid-ABC assessments with conditional audio name-call cues.",
        diagnosis_label_scope="Behavioral orienting / social-attention ratings and conditional clinical metadata subject to access.",
        age_range_notes="Toddler/early-childhood screening age range (approx. 15-30 months).",
        recording_notes="Structured tabletop clinician-child interaction; audio cues needed for response-to-name timing.",
        known_limitations=[
            "Access-restricted dataset; response-to-name indicators remain conditional when cues are unavailable.",
            "Tabletop framing may occlude lower-body/hip landmarks.",
        ],
        requires_dua=True,
    ),
}


def get_dataset_limits(source: DatasetSourceName) -> DatasetLimitMetadata:
    """Return documented cohort, label, and recording limitation metadata for a dataset."""
    return DATASET_LIMITS_REGISTRY[source]
