from __future__ import annotations

import re
from typing import Dict, Iterable, Mapping, Tuple

from .models import DivisionProfile


# PRC National Health Commission Medical Institution Diagnosis and Treatment
# Subject Catalog. Hospital-local names are aliases; these codes remain the
# canonical routing keys.
CANONICAL_FIRST_LEVEL: Dict[str, str] = {
    "01": "Preventive Care",
    "02": "General Practice",
    "03": "Internal Medicine",
    "04": "Surgery",
    "05": "Obstetrics and Gynecology",
    "06": "Women's Health",
    "07": "Pediatrics",
    "08": "Pediatric Surgery",
    "09": "Child Health",
    "10": "Ophthalmology",
    "11": "Otolaryngology",
    "12": "Stomatology",
    "13": "Dermatology",
    "14": "Medical Aesthetics",
    "15": "Psychiatry",
    "16": "Infectious Diseases",
    "17": "Tuberculosis",
    "18": "Endemic Diseases",
    "19": "Oncology",
    "20": "Emergency Medicine",
    "21": "Rehabilitation Medicine",
    "22": "Sports Medicine",
    "23": "Occupational Medicine",
    "24": "Hospice and Palliative Care",
    "25": "Special and Military Medicine",
    "26": "Anesthesiology",
    "27": "Pain Medicine",
    "28": "Critical Care Medicine",
    "30": "Laboratory Medicine",
    "31": "Pathology",
    "32": "Medical Imaging",
    "50": "Traditional Chinese Medicine",
    "51": "Ethnic Medicine",
    "52": "Integrated Chinese and Western Medicine",
}


MEDICAL_CORE = (
    "interval_events",
    "current_symptoms",
    "vital_sign_trends",
    "objective_results",
    "treatment_response",
    "active_problems",
    "documented_plan",
    "disposition_barriers",
)

SURGICAL_CORE = (
    "procedure_and_postoperative_day",
    "physiological_stability",
    "pain_control",
    "wound_and_drain_status",
    "nutrition_and_tolerance",
    "bowel_and_bladder_function",
    "infection_surveillance",
    "vte_prophylaxis",
    "mobility_and_rehabilitation",
    "documented_plan",
)

COMMON_PROHIBITIONS = (
    "Do not infer a patient finding from a diagnosis or specialty name.",
    "Do not turn a general recommendation into an executed treatment or order.",
)


def _profile(
    code: str,
    name: str,
    family: str,
    facets: Iterable[str],
    *,
    aliases: Iterable[str] = (),
    parent_code: str = "",
    report_mode: str = "ward_round",
    hints: Mapping[str, str] | None = None,
    rules: Iterable[str] = (),
) -> DivisionProfile:
    return DivisionProfile(
        canonical_code=code,
        canonical_name=name,
        family=family,
        required_facets=tuple(facets),
        aliases=tuple(aliases),
        parent_code=parent_code,
        report_mode=report_mode,
        retrieval_hints=dict(hints or {}),
        prohibited_inferences=COMMON_PROHIBITIONS + tuple(rules),
    )


DIVISION_PROFILES: Dict[str, DivisionProfile] = {
    "01": _profile("01", "Preventive Care", "preventive", ("preventive_services", "risk_factors", "follow_up"), aliases=("预防保健科",), report_mode="consultation"),
    "02": _profile("02", "General Practice", "medical_family", MEDICAL_CORE, aliases=("全科医疗科", "全科医学科")),
    "03": _profile("03", "Internal Medicine", "medical_family", MEDICAL_CORE, aliases=("内科",)),
    "04": _profile("04", "Surgery", "surgical_family", SURGICAL_CORE, aliases=("外科",)),
    "05": _profile("05", "Obstetrics and Gynecology", "obgyn", ("interval_events", "maternal_or_gynecologic_status", "bleeding", "pain", "procedure_or_labor_status", "fetal_status_when_applicable", "documented_plan", "disposition_barriers"), aliases=("妇产科", "妇科", "产科"), rules=("Do not infer pregnancy, gestational age, fetal status, or postpartum day.",)),
    "06": _profile("06", "Women's Health", "preventive", ("life_stage", "screening", "risk_factors", "counseling", "follow_up"), aliases=("妇女保健科",), report_mode="consultation"),
    "07": _profile("07", "Pediatrics", "pediatric_family", ("interval_events", "age_and_weight", "caregiver_observations", "vital_sign_trends", "intake_and_output", "objective_results", "medication_response", "active_problems", "documented_plan"), aliases=("儿科",), rules=("Do not calculate or recommend a weight-based dose unless a deterministic calculator supplied it.",)),
    "08": _profile("08", "Pediatric Surgery", "pediatric_surgical_family", SURGICAL_CORE + ("age_and_weight", "caregiver_observations"), aliases=("小儿外科",), rules=("Do not calculate pediatric fluid or medication doses in the language model.",)),
    "09": _profile("09", "Child Health", "preventive", ("growth", "development", "nutrition", "screening", "caregiver_concerns", "follow_up"), aliases=("儿童保健科",), report_mode="consultation"),
    "10": _profile("10", "Ophthalmology", "organ_specialty", ("laterality", "visual_acuity", "pupils", "intraocular_pressure", "anterior_segment", "posterior_segment", "procedure_status", "documented_plan"), aliases=("眼科",), rules=("Never infer laterality or visual acuity.",)),
    "11": _profile("11", "Otolaryngology", "organ_specialty", ("airway", "bleeding", "swallowing", "hearing_or_vestibular_status", "packing_and_drains", "procedure_status", "documented_plan"), aliases=("耳鼻咽喉科", "ENT")),
    "12": _profile("12", "Stomatology", "organ_specialty", ("airway", "oral_intake", "occlusion", "wound", "facial_sensation", "imaging", "procedure_status", "documented_plan"), aliases=("口腔科", "口腔颌面外科")),
    "13": _profile("13", "Dermatology", "organ_specialty", ("lesion_morphology", "distribution", "mucosal_involvement", "progression", "infection_signs", "treatment_response", "documented_plan"), aliases=("皮肤科",)),
    "14": _profile("14", "Medical Aesthetics", "procedural", ("procedure", "site", "wound", "pain", "complications", "aftercare"), aliases=("医疗美容科",), report_mode="consultation"),
    "15": _profile("15", "Psychiatry", "psychiatry", ("mental_status", "self_harm_risk", "violence_risk", "capacity", "legal_status", "medication_response", "observation_level", "documented_plan"), aliases=("精神科", "心理科"), rules=("Do not infer risk, capacity, or legal status from diagnosis alone.",)),
    "16": _profile("16", "Infectious Diseases", "medical_family", ("syndrome_timeline", "vital_sign_trends", "microbiology", "isolation_status", "antimicrobial_course", "source_control", "organ_function", "documented_plan"), aliases=("传染科", "感染科")),
    "17": _profile("17", "Tuberculosis", "medical_family", ("isolation_status", "microbiology", "imaging", "treatment_regimen", "treatment_tolerance", "public_health_status", "documented_plan"), aliases=("结核病科",)),
    "18": _profile("18", "Endemic Diseases", "medical_family", MEDICAL_CORE, aliases=("地方病科",)),
    "19": _profile("19", "Oncology", "oncology", ("cancer_status", "treatment_cycle", "treatment_toxicity", "blood_counts", "infection", "pain", "nutrition", "goals_of_care", "documented_plan"), aliases=("肿瘤科",)),
    "20": _profile("20", "Emergency Medicine", "emergency", ("presenting_instability", "immediate_interventions", "reassessment", "diagnostic_results", "active_risks", "disposition_and_handoff"), aliases=("急诊医学科", "急诊科"), report_mode="consultation"),
    "21": _profile("21", "Rehabilitation Medicine", "rehabilitation", ("functional_baseline", "current_function", "mobility", "activities_of_daily_living", "therapy_participation", "barriers", "goals", "disposition"), aliases=("康复医学科", "康复科")),
    "22": _profile("22", "Sports Medicine", "organ_specialty", ("injury_site", "laterality", "function", "imaging", "treatment_response", "activity_restrictions", "rehabilitation_plan"), aliases=("运动医学科",), report_mode="consultation"),
    "23": _profile("23", "Occupational Medicine", "occupational", ("exposure_history", "symptoms", "objective_findings", "work_restrictions", "reporting_status", "follow_up"), aliases=("职业病科",), report_mode="consultation"),
    "24": _profile("24", "Hospice and Palliative Care", "palliative", ("symptom_burden", "goals_of_care", "decision_making_capacity", "family_communication", "treatment_limits", "comfort_plan"), aliases=("临终关怀科", "缓和医疗科", "安宁疗护")),
    "25": _profile("25", "Special and Military Medicine", "special_medicine", ("operational_context", "exposure_or_environment", "fitness_status", "restrictions", "follow_up"), aliases=("特种医学与军事医学科",), report_mode="consultation"),
    "26": _profile("26", "Anesthesiology", "perioperative", ("airway", "anesthetic_or_procedure_status", "hemodynamics", "respiratory_status", "pain_control", "post_anesthetic_complications", "handoff"), aliases=("麻醉科",)),
    "27": _profile("27", "Pain Medicine", "pain", ("pain_phenotype", "severity_and_function", "analgesic_exposure", "interventions", "response", "adverse_effects", "documented_plan"), aliases=("疼痛科",)),
    "28": _profile("28", "Critical Care Medicine", "critical_care", ("airway_and_ventilation", "circulation_and_vasopressors", "neurologic_status", "renal_and_fluid_status", "infection", "nutrition", "devices", "prophylaxis", "goals_of_care", "documented_plan"), aliases=("重症医学科", "ICU", "重症监护室")),
    "30": _profile("30", "Laboratory Medicine", "diagnostic", ("specimen", "method", "result", "reference_or_flag", "limitations", "critical_result_notification"), aliases=("医学检验科", "检验科"), report_mode="diagnostic_summary"),
    "31": _profile("31", "Pathology", "diagnostic", ("specimen", "gross_findings", "microscopic_findings", "diagnosis", "ancillary_tests", "limitations"), aliases=("病理科",), report_mode="diagnostic_summary"),
    "32": _profile("32", "Medical Imaging", "diagnostic", ("modality", "anatomic_site", "laterality", "findings", "comparison", "impression", "limitations"), aliases=("医学影像科", "影像科", "放射科"), report_mode="diagnostic_summary"),
    "50": _profile("50", "Traditional Chinese Medicine", "traditional_medicine", ("current_status", "traditional_pattern_when_documented", "treatment_modality", "response", "interaction_risks", "documented_plan"), aliases=("中医科",)),
    "51": _profile("51", "Ethnic Medicine", "traditional_medicine", ("current_status", "registered_tradition", "treatment_modality", "response", "interaction_risks", "documented_plan"), aliases=("民族医学科",)),
    "52": _profile("52", "Integrated Chinese and Western Medicine", "integrated_medicine", ("current_status", "western_medical_management", "traditional_management", "response", "interaction_risks", "documented_plan"), aliases=("中西医结合科",)),
}


def _medical_profile(code: str, name: str, extra: Iterable[str], aliases: Iterable[str], hints: Mapping[str, str] | None = None) -> DivisionProfile:
    return _profile(code, name, "medical_family", MEDICAL_CORE + tuple(extra), aliases=aliases, parent_code="03", hints=hints)


DIVISION_PROFILES.update({
    "03.01": _medical_profile("03.01", "Respiratory Medicine", ("oxygen_and_devices", "respiratory_effort", "blood_gases", "pulmonary_imaging", "microbiology"), ("呼吸内科", "呼吸与危重症医学科")),
    "03.02": _medical_profile("03.02", "Gastroenterology", ("abdominal_findings", "oral_intake", "stool_or_bleeding", "liver_tests", "endoscopy", "nutrition"), ("消化内科",)),
    "03.03": _medical_profile("03.03", "Neurology", ("mental_status", "focal_neurologic_exam", "seizure_activity", "swallowing", "mobility", "neurologic_imaging"), ("神经内科",)),
    "03.04": _medical_profile("03.04", "Cardiovascular Medicine", ("rhythm", "hemodynamics", "perfusion", "congestion", "cardiac_biomarkers", "ecg_and_echo", "fluid_balance"), ("心血管内科", "心内科")),
    "03.05": _medical_profile("03.05", "Hematology", ("blood_count_trends", "bleeding", "infection", "transfusions", "anticoagulation", "marrow_or_pathology"), ("血液内科", "血液科")),
    "03.06": _medical_profile("03.06", "Nephrology", ("creatinine_trend", "urine_output", "electrolytes", "acid_base_status", "dialysis_access", "renal_replacement_therapy"), ("肾病学专业", "肾内科")),
    "03.07": _medical_profile("03.07", "Endocrinology", ("glucose_trend", "hypoglycemia", "insulin_exposure", "nutrition", "endocrine_laboratory_results"), ("内分泌科",)),
    "03.08": _medical_profile("03.08", "Immunology and Rheumatology", ("disease_activity_findings", "organ_involvement", "immunosuppression", "infection_surveillance"), ("免疫学专业", "风湿免疫科")),
    "03.09": _medical_profile("03.09", "Allergy", ("exposure", "reaction_timeline", "airway", "skin_or_mucosal_findings", "treatment_response"), ("变态反应专业", "过敏反应科")),
    "03.10": _medical_profile("03.10", "Geriatrics", ("functional_baseline", "cognition_and_delirium", "falls", "nutrition", "polypharmacy", "caregiver_and_disposition"), ("老年病专业", "老年医学科")),
})


def _surgical_profile(code: str, name: str, extra: Iterable[str], aliases: Iterable[str], rules: Iterable[str] = ()) -> DivisionProfile:
    return _profile(code, name, "surgical_family", SURGICAL_CORE + tuple(extra), aliases=aliases, parent_code="04", rules=rules)


DIVISION_PROFILES.update({
    "04.01": _surgical_profile("04.01", "General Surgery", ("abdominal_findings", "diet", "bowel_function", "stoma_status", "pathology_status"), ("普通外科", "普外科")),
    "04.02": _surgical_profile("04.02", "Neurosurgery", ("level_of_consciousness", "pupils", "focal_neurologic_exam", "intracranial_pressure", "cranial_drains", "seizure_activity", "postoperative_imaging"), ("神经外科",)),
    "04.03": _surgical_profile(
        "04.03",
        "Orthopedics",
        ("anatomic_site_and_laterality", "distal_neurovascular_status", "imaging_and_alignment", "weight_bearing_status"),
        ("骨科", "创伤骨科", "脊柱外科", "关节外科", "手足外科"),
        rules=(
            "Never infer laterality from a diagnosis title alone.",
            "Never infer weight-bearing status from a procedure name.",
            "Do not describe fracture stability or alignment without imaging or clinician evidence.",
            "Do not describe a wound as clean or healed unless directly documented.",
        ),
    ),
    "04.04": _surgical_profile("04.04", "Urology", ("urine_output", "hematuria", "renal_function", "catheter_stent_or_nephrostomy", "obstruction", "voiding_trial"), ("泌尿外科",)),
    "04.05": _surgical_profile("04.05", "Thoracic Surgery", ("airway_and_oxygenation", "chest_tubes", "air_leak", "pulmonary_imaging"), ("胸外科",)),
    "04.06": _surgical_profile("04.06", "Cardiovascular Surgery", ("hemodynamics", "perfusion", "rhythm", "chest_tubes", "cardiac_imaging", "antithrombotic_management"), ("心脏大血管外科", "心外科")),
    "04.07": _surgical_profile("04.07", "Burns Surgery", ("burn_extent", "airway_injury", "fluid_balance", "wound_coverage", "temperature", "nutrition"), ("烧伤外科", "烧伤科")),
    "04.08": _surgical_profile("04.08", "Plastic Surgery", ("procedure_site", "flap_or_graft_perfusion", "wound", "drains", "donor_site"), ("整形外科",)),
})


_ALIAS_TO_CODE: Dict[str, str] = {"61": "28", "综合重症监护室": "28"}
for _code, _profile_value in DIVISION_PROFILES.items():
    for _alias in (_code, _profile_value.canonical_name, *_profile_value.aliases):
        _ALIAS_TO_CODE[re.sub(r"\s+", "", _alias).casefold()] = _code


def resolve_division(code_or_alias: str) -> DivisionProfile:
    """Resolve only an explicit department code/name; never infer from disease."""
    normalized = re.sub(r"\s+", "", str(code_or_alias)).casefold()
    code = _ALIAS_TO_CODE.get(normalized)
    if code:
        return DIVISION_PROFILES[code]
    code_candidate = str(code_or_alias).strip().rstrip(".")
    if code_candidate in DIVISION_PROFILES:
        return DIVISION_PROFILES[code_candidate]
    first_level = code_candidate.split(".", 1)[0]
    if first_level in DIVISION_PROFILES:
        return DIVISION_PROFILES[first_level]
    raise ValueError(
        f"Unknown division '{code_or_alias}'. Use an authoritative division code or configured alias."
    )


def profile_rows() -> Tuple[Tuple[str, str, str], ...]:
    return tuple(
        (code, profile.canonical_name, profile.report_mode)
        for code, profile in sorted(DIVISION_PROFILES.items())
    )
