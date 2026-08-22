import os
import sys
import json
import time
import glob
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

# Ensure project root is in sys.path for absolute imports
PROJECT_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from automation.router import PatientExecutionPlan
from automation.adapters import normalize_alzheimer, normalize_stroke, normalize_hemorrhage

import subprocess

class ModelRunner:
    def __init__(self, output_base_dir: str):
        self.output_base_dir = Path(output_base_dir)
        self.output_base_dir.mkdir(parents=True, exist_ok=True)
        # We no longer cache hemorrhage_model because models run in isolated processes

    def run_plan(self, plan: PatientExecutionPlan) -> Dict[str, Any]:
        result = {
            "patient_id": plan.patient_id,
            "execution_timestamp": datetime.now().isoformat(),
            "execution_plan": {
                "alzheimer_required": plan.alzheimer_required,
                "stroke_required": plan.stroke_required,
                "hemorrhage_required": plan.hemorrhage_required
            },
            "model_results": {},
            "normalized_summary": {},
            "provenance": plan.provenance,
            "system_metadata": {
                "version": "1.0",
                "environment": "Production"
            },
            "execution_log": []
        }
        
        patient_out_dir = self.output_base_dir / plan.patient_id
        patient_out_dir.mkdir(parents=True, exist_ok=True)

        if plan.alzheimer_required:
            alz_res, alz_log = self._run_alzheimer(plan, patient_out_dir)
            result["model_results"]["alzheimer"] = alz_res
            result["execution_log"].append(alz_log)
        else:
            result["model_results"]["alzheimer"] = {"status": "not_run"}
            
        if plan.stroke_required:
            str_res, str_log = self._run_stroke(plan, patient_out_dir)
            result["model_results"]["stroke"] = str_res
            result["execution_log"].append(str_log)
        else:
            result["model_results"]["stroke"] = {"status": "not_run"}
            
        if plan.hemorrhage_required:
            hem_res, hem_log = self._run_hemorrhage(plan, patient_out_dir)
            result["model_results"]["hemorrhage"] = hem_res
            result["execution_log"].append(hem_log)
        else:
            result["model_results"]["hemorrhage"] = {"status": "not_run"}
            
        # Build normalized summary
        result["normalized_summary"] = {
            "alzheimer": result["model_results"]["alzheimer"].get("normalized_summary", {"available": False}),
            "stroke": result["model_results"]["stroke"].get("normalized_summary", {"available": False}),
            "hemorrhage": result["model_results"]["hemorrhage"].get("normalized_summary", {"available": False})
        }
        
        # Save to JSON
        output_file = patient_out_dir / "unified_result.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            
        return result

    def _run_alzheimer(self, plan: PatientExecutionPlan, output_dir: Path) -> tuple:
        start_time = time.time()
        log = {
            "model": "alzheimer",
            "start_time": datetime.now().isoformat(),
            "input_path": None,
            "status": "pending",
            "error": None
        }
        result_dict = {"status": "failed", "raw_result": None, "normalized_summary": None}
        
        try:
            source_case = plan.provenance.get("alzheimer_current", {}).get("source_case")
            if not source_case:
                raise ValueError("Missing alzheimer_current.source_case in provenance")
                
            dataset_path = PROJECT_ROOT / "ALZHEIMER" / "OASIS_UNEST_DATA" / source_case
            log["input_path"] = str(dataset_path)
            
            temp_out = output_dir / "alz_temp.json"
            worker_script = PROJECT_ROOT / "automation" / "worker_alzheimer.py"
            
            cmd = [sys.executable, str(worker_script), "--dataset_path", str(dataset_path), "--output_file", str(temp_out)]
            env = os.environ.copy()
            env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
            res = subprocess.run(cmd, capture_output=True, text=True, env=env)
            
            if res.returncode != 0:
                raise RuntimeError(f"Alzheimer worker failed: {res.stderr}")
                
            with open(temp_out, 'r') as f:
                normalized = json.load(f)
                
            temp_out.unlink(missing_ok=True)
            
            result_dict["status"] = "success"
            result_dict["raw_result"] = "Stored natively in patient_analysis object."
            result_dict["normalized_summary"] = normalized
            
            log["status"] = "success"
        except Exception as e:
            err_msg = traceback.format_exc()
            log["status"] = "failed"
            log["error"] = err_msg
            result_dict["error"] = str(e)
            
        end_time = time.time()
        log["end_time"] = datetime.now().isoformat()
        log["duration"] = round(end_time - start_time, 2)
        
        return result_dict, log

    def _run_stroke(self, plan: PatientExecutionPlan, output_dir: Path) -> tuple:
        start_time = time.time()
        log = {
            "model": "stroke",
            "start_time": datetime.now().isoformat(),
            "input_path": plan.stroke_input_path,
            "status": "pending",
            "error": None
        }
        result_dict = {"status": "failed", "raw_result": None, "normalized_summary": None}
        
        try:
            stroke_dir = plan.stroke_input_path
            adc_files = glob.glob(os.path.join(stroke_dir, "*ADC*.nii*"))
            trace_files = glob.glob(os.path.join(stroke_dir, "*TRACE*.nii*"))
            
            if not adc_files or not trace_files:
                raise FileNotFoundError("ADC or TRACE files missing in stroke_current")
                
            stroke_out_dir = output_dir / "stroke_output"
            stroke_out_dir.mkdir(exist_ok=True)
            
            temp_out = output_dir / "str_temp.json"
            worker_script = PROJECT_ROOT / "automation" / "worker_stroke.py"
            
            cmd = [sys.executable, str(worker_script), 
                   "--adc_path", adc_files[0], 
                   "--trace_path", trace_files[0], 
                   "--stroke_out_dir", str(stroke_out_dir),
                   "--output_file", str(temp_out)]
                   
            env = os.environ.copy()
            env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
            res = subprocess.run(cmd, capture_output=True, text=True, env=env)
            
            if res.returncode != 0:
                raise RuntimeError(f"Stroke worker failed: {res.stderr}")
                
            with open(temp_out, 'r') as f:
                normalized = json.load(f)
                
            temp_out.unlink(missing_ok=True)
            
            result_dict["status"] = "success"
            result_dict["raw_result"] = "Stored in output directory"
            result_dict["normalized_summary"] = normalized
            
            log["status"] = "success"
        except Exception as e:
            err_msg = traceback.format_exc()
            log["status"] = "failed"
            log["error"] = err_msg
            result_dict["error"] = str(e)
            
        end_time = time.time()
        log["end_time"] = datetime.now().isoformat()
        log["duration"] = round(end_time - start_time, 2)
        
        return result_dict, log

    def _run_hemorrhage(self, plan: PatientExecutionPlan, output_dir: Path) -> tuple:
        start_time = time.time()
        log = {
            "model": "hemorrhage",
            "start_time": datetime.now().isoformat(),
            "input_path": plan.hemorrhage_input_path,
            "status": "pending",
            "error": None
        }
        result_dict = {"status": "failed", "raw_result": None, "normalized_summary": None}
        
        try:
            hem_dir = plan.hemorrhage_input_path
            
            temp_out = output_dir / "hem_temp.json"
            worker_script = PROJECT_ROOT / "automation" / "worker_hemorrhage.py"
            
            cmd = [sys.executable, str(worker_script), "--dataset_dir", str(hem_dir), "--output_file", str(temp_out)]
            env = os.environ.copy()
            env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
            res = subprocess.run(cmd, capture_output=True, text=True, env=env)
            
            if res.returncode != 0:
                raise RuntimeError(f"Hemorrhage worker failed: {res.stderr}")
                
            with open(temp_out, 'r') as f:
                normalized = json.load(f)
                
            temp_out.unlink(missing_ok=True)
            
            result_dict["status"] = "success"
            result_dict["raw_result"] = "Stored natively in PatientAnalysisResult object."
            result_dict["normalized_summary"] = normalized
            
            log["status"] = "success"
        except Exception as e:
            err_msg = traceback.format_exc()
            log["status"] = "failed"
            log["error"] = err_msg
            result_dict["error"] = str(e)
            
        end_time = time.time()
        log["end_time"] = datetime.now().isoformat()
        log["duration"] = round(end_time - start_time, 2)
        
        return result_dict, log
