# master_pipeline.py
# Complete automated medical data extraction pipeline
# Runs Phase 1, Phase 2, and merging automatically

import subprocess
import sys
import os
import time
from datetime import datetime

def run_command(cmd, description):
    """Run a command and handle errors"""
    print(f"\n{'='*60}")
    print(f" {description}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, encoding='utf-8')
        
        # Print output in real-time
        if result.stdout:
            print(result.stdout)
        
        if result.stderr:
            print("STDERR:", result.stderr)
        
        if result.returncode != 0:
            print(f" ERROR: {description} failed with return code {result.returncode}")
            return False
        
        print(f" {description} completed successfully!")
        return True
        
    except Exception as e:
        print(f" ERROR running {description}: {e}")
        return False

def check_files_exist(files, description):
    """Check if required files exist"""
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        print(f" Missing files for {description}: {missing}")
        return False
    print(f" All required files found for {description}")
    return True

def clean_old_outputs():
    """Remove old output files to start fresh"""
    old_files = [
        "fully_automated_medical_data.csv",
        "phase2_new_variables.csv", 
        "final_comprehensive_dataset.csv",
        "phase2_pattern_discoveries.json",
        "phase2_variable_proposals.txt",
        "debug_raw_llm_output.json"
    ]
    
    removed = []
    for file in old_files:
        if os.path.exists(file):
            os.remove(file)
            removed.append(file)
    
    if removed:
        print(f" Cleaned old outputs: {removed}")
    else:
        print(" No old outputs to clean")

def main():
    """Main pipeline orchestrator"""
    
    start_time = datetime.now()
    print(" MEDICAL DATA EXTRACTION PIPELINE")
    print("="*60)
    print(f" Started at: {start_time.strftime('%H:%M:%S')}")
    print("="*60)
    
    # Step 0: Check prerequisites
    print("\n STEP 0: Checking prerequisites...")
    
    required_files = [
        "extract_medical.py",
        "phase2_pattern_analysis.py", 
        "phase2_variable_extraction.py",
        "merge_phase1_phase2.py",
        "prompt_keys.txt"
    ]
    
    if not check_files_exist(required_files, "pipeline execution"):
        print(" Cannot proceed - missing required files!")
        return False
    
    # Check for .docx files
    docx_files = [f for f in os.listdir('.') if f.endswith('.docx')]
    if not docx_files:
        print(" No .docx files found in current directory!")
        return False
    
    print(f" Found {len(docx_files)} .docx files to process")
    for i, file in enumerate(docx_files[:5], 1):  # Show first 5
        print(f"   {i}. {file}")
    if len(docx_files) > 5:
        print(f"   ... and {len(docx_files) - 5} more files")
    
    # Step 1: Clean old outputs
    print("\n STEP 1: Cleaning old outputs...")
    clean_old_outputs()
    
    # Step 2: Phase 1 - Main extraction
    print("\n STEP 2: Phase 1 - Main data extraction...")
    if not run_command("python extract_medical.py", "Phase 1 - Main extraction"):
        return False
    
    if not os.path.exists("fully_automated_medical_data.csv"):
        print(" Phase 1 failed - no output CSV created!")
        return False
    
    # Step 3: Phase 2a - Pattern discovery
    print("\n STEP 3: Phase 2a - Pattern discovery...")
    if not run_command("python phase2_pattern_analysis.py", "Phase 2a - Pattern discovery"):
        return False
    
    if not os.path.exists("phase2_variable_proposals.txt"):
        print(" Phase 2a failed - no pattern analysis output!")
        return False
    
    # Step 4: Phase 2b - Variable extraction
    print("\n STEP 4: Phase 2b - Variable extraction...")
    if not run_command("python phase2_variable_extraction.py", "Phase 2b - Variable extraction"):
        return False
    
    if not os.path.exists("phase2_new_variables.csv"):
        print(" Phase 2b failed - no new variables CSV created!")
        return False
    
    # Step 5: Final merge
    print("\n STEP 5: Final merge...")
    if not run_command("python merge_phase1_phase2.py", "Final dataset merge"):
        return False
    
    if not os.path.exists("final_comprehensive_dataset.csv"):
        print(" Final merge failed - no comprehensive dataset created!")
        return False
    
    # Step 6: Final diagnostics
    print("\n STEP 6: Final quality check...")
    if os.path.exists("diagnose_issues.py"):
        run_command("python diagnose_issues.py", "Quality diagnostics")
    
    # Summary
    end_time = datetime.now()
    duration = end_time - start_time
    
    print("\n" + "="*60)
    print(" PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f" Started:  {start_time.strftime('%H:%M:%S')}")
    print(f" Finished: {end_time.strftime('%H:%M:%S')}")
    print(f" Duration: {duration}")
    
    # Show final outputs
    print(f"\n FINAL OUTPUTS:")
    final_files = [
        "fully_automated_medical_data.csv",
        "phase2_new_variables.csv",
        "final_comprehensive_dataset.csv",
        "phase2_variable_proposals.txt"
    ]
    
    for file in final_files:
        if os.path.exists(file):
            size = os.path.getsize(file)
            print(f"    {file} ({size:,} bytes)")
        else:
            print(f"    {file} (missing)")
    
    print(f"\n READY FOR SPSS ANALYSIS!")
    print(f" Main dataset: final_comprehensive_dataset.csv")
    
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        print("\n Pipeline failed! Check errors above.")
        sys.exit(1)
    else:
        print("\n Pipeline completed successfully!")
        sys.exit(0)