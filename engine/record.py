"""ExperimentRecord v1 — Schema validado para WSP.

Implementa el schema definido en ENGINE_RECORD_SCHEMA.md.
Valida campos requeridos, tipos, y reglas de keep-if-better.
"""
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SCHEMA_VERSION = "1.0"

REQUIRED_FIELDS = {
    "hypothesis": str,
    "evidence": str,
    "target": dict,
    "intervention": dict,
    "benchmark_version": str,
    "baseline": dict,
    "candidate": dict,
    "placebo": dict,
    "holdout": dict,
    "conclusion": str,
    "verdict": str,
    "timestamp": str,
}

VALID_CONCLUSIONS = {"SUPPORTED", "REJECTED", "INCONCLUSIVE"}
VALID_VERDICTS = {"keep", "discard"}


class ExperimentRecord:
    """Representa un experimento WSP completo con validación."""
    
    def __init__(self, **kwargs):
        self.data = kwargs
        self.data["schema_version"] = SCHEMA_VERSION
        if "timestamp" not in self.data:
            self.data["timestamp"] = datetime.now().isoformat()
    
    def validate(self) -> Tuple[bool, List[str]]:
        """Valida el record contra el schema.
        
        Returns:
            (is_valid, list_of_errors)
        """
        errors = []
        
        # Check required fields
        for field, expected_type in REQUIRED_FIELDS.items():
            if field not in self.data:
                errors.append(f"Missing required field: {field}")
            elif not isinstance(self.data[field], expected_type):
                errors.append(f"Field {field} has wrong type: expected {expected_type}, got {type(self.data[field])}")
        
        # Validate conclusion
        if "conclusion" in self.data:
            if self.data["conclusion"] not in VALID_CONCLUSIONS:
                errors.append(f"Invalid conclusion: {self.data['conclusion']}. Must be one of {VALID_CONCLUSIONS}")
        
        # Validate verdict
        if "verdict" in self.data:
            if self.data["verdict"] not in VALID_VERDICTS:
                errors.append(f"Invalid verdict: {self.data['verdict']}. Must be one of {VALID_VERDICTS}")
        
        # Keep-if-better rule: if SUPPORTED, candidate must be better than baseline
        if self.data.get("conclusion") == "SUPPORTED":
            baseline_result = self.data.get("baseline", {}).get("result")
            candidate_result = self.data.get("candidate", {}).get("result")
            
            if baseline_result is not None and candidate_result is not None:
                if candidate_result <= baseline_result:
                    errors.append(f"Keep-if-better violation: SUPPORTED requires candidate ({candidate_result}) > baseline ({baseline_result})")
        
        # Placebo check: if there's an intervention, placebo is required
        if "intervention" in self.data and self.data["intervention"]:
            if not self.data.get("placebo"):
                errors.append("Placebo is required when there's an intervention")
        
        return (len(errors) == 0, errors)
    
    def to_dict(self) -> dict:
        return self.data
    
    def to_json(self, indent=2) -> str:
        return json.dumps(self.data, indent=indent, ensure_ascii=False)
    
    def save(self, filepath: Path):
        """Guarda el record en un archivo JSON."""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        filepath.write_text(self.to_json(), encoding="utf-8")
    
    @classmethod
    def from_json(cls, json_str: str) -> "ExperimentRecord":
        data = json.loads(json_str)
        return cls(**data)
    
    @classmethod
    def from_file(cls, filepath: Path) -> "ExperimentRecord":
        data = json.loads(filepath.read_text(encoding="utf-8"))
        return cls(**data)


def validate_record(record: ExperimentRecord) -> Tuple[bool, List[str]]:
    """Función helper para validar un record."""
    return record.validate()


def create_record_from_edit(
    edit_file: Path,
    manifest_file: Path,
    hypothesis: str,
    evidence: str,
    baseline_result: float,
    candidate_result: float,
    placebo_result: float,
    baseline_n: int = 50,
    candidate_n: int = 50,
    placebo_n: int = 50,
    seed: int = 42,
    benchmark_version: str = "rig/math500.py@unknown",
    control_tensor: Optional[str] = None,
) -> ExperimentRecord:
    """Crea un ExperimentRecord a partir de un archivo de edición y resultados.
    
    Args:
        edit_file: Archivo de edición JSON
        manifest_file: Manifest del modelo editado
        hypothesis: Hipótesis mecánica
        evidence: Evidencia que apoya la hipótesis
        baseline_result: Resultado del baseline
        candidate_result: Resultado del candidato
        placebo_result: Resultado del placebo
        baseline_n: Número de prompts en baseline
        candidate_n: Número de prompts en candidato
        placebo_n: Número de prompts en placebo
        seed: Seed usada
        benchmark_version: Versión del benchmark
        control_tensor: Tensor de control usado en placebo
    
    Returns:
        ExperimentRecord validado
    """
    edit_data = json.loads(edit_file.read_text(encoding="utf-8"))
    manifest_data = json.loads(manifest_file.read_text(encoding="utf-8"))
    
    # Determine conclusion and verdict
    if candidate_result > baseline_result and placebo_result <= baseline_result:
        conclusion = "SUPPORTED"
        verdict = "keep"
    elif candidate_result <= baseline_result:
        conclusion = "REJECTED"
        verdict = "discard"
    else:
        conclusion = "INCONCLUSIVE"
        verdict = "discard"
    
    record = ExperimentRecord(
        hypothesis=hypothesis,
        evidence=evidence,
        target={
            "tensors": [op.get("tensor") for op in edit_data.get("ops", [])],
            "method": edit_data.get("ops", [{}])[0].get("type"),
            "params": edit_data.get("ops", [{}])[0],
        },
        intervention={
            "file": str(edit_file),
            "manifest": str(manifest_file),
            "model_hash": manifest_data.get("sha256", ""),
            "n_params_modified": manifest_data.get("n_params_modified", 0),
            "target_frac": manifest_data.get("target_frac", 0),
        },
        benchmark_version=benchmark_version,
        baseline={
            "result": baseline_result,
            "n": baseline_n,
            "seed": seed,
        },
        candidate={
            "result": candidate_result,
            "n": candidate_n,
            "seed": seed,
        },
        placebo={
            "result": placebo_result,
            "n": placebo_n,
            "seed": seed,
            "control_tensor": control_tensor,
        },
        holdout={
            "math500": {"result": None, "n": None},
            "code": {"result": None, "n": None},
            "if": {"result": None, "n": None},
        },
        conclusion=conclusion,
        verdict=verdict,
        notas=f"Auto-generated from {edit_file.name}",
    )
    
    return record