# merge_phase1_phase2.py
# Combine Phase 1 and Phase 2 datasets using File column as key

import pandas as pd

def main():
    """Merge Phase 1 and Phase 2 datasets"""
    
    print(" Starting Phase 1 + Phase 2 merge...")
    print("=" * 50)
    
    # Load Phase 1 data
    try:
        df_phase1 = pd.read_csv("fully_automated_medical_data.csv")
        print(f" Phase 1 loaded: {len(df_phase1)} records, {len(df_phase1.columns)} columns")
    except FileNotFoundError:
        print(" Error: fully_automated_medical_data.csv not found!")
        return
    
    # Load Phase 2 data
    try:
        df_phase2 = pd.read_csv("phase2_new_variables.csv")
        print(f" Phase 2 loaded: {len(df_phase2)} records, {len(df_phase2.columns)} columns")
    except FileNotFoundError:
        print(" Error: phase2_new_variables.csv not found!")
        print("   Make sure to run phase2_variable_extraction.py first")
        return
    
    # Verify File column exists in both datasets
    if "File" not in df_phase1.columns:
        print(" Error: 'File' column not found in Phase 1 data")
        return
    
    if "File" not in df_phase2.columns:
        print(" Error: 'File' column not found in Phase 2 data")
        return
    
    # Check for matching files
    phase1_files = set(df_phase1["File"])
    phase2_files = set(df_phase2["File"])
    
    common_files = phase1_files & phase2_files
    missing_in_phase2 = phase1_files - phase2_files
    extra_in_phase2 = phase2_files - phase1_files
    
    print(f"\n File matching analysis:")
    print(f"   Common files: {len(common_files)}")
    print(f"   Missing in Phase 2: {len(missing_in_phase2)}")
    print(f"   Extra in Phase 2: {len(extra_in_phase2)}")
    
    if missing_in_phase2:
        print(f"     Files missing in Phase 2: {list(missing_in_phase2)[:3]}...")
    
    # Perform left join to keep all Phase 1 records
    print(f"\n Merging datasets...")
    df_merged = df_phase1.merge(df_phase2, on="File", how="left")
    
    print(f" Merge complete!")
    print(f" Final dataset: {len(df_merged)} records, {len(df_merged.columns)} columns")
    
    # Check for any merge issues
    phase2_cols = [col for col in df_phase2.columns if col != "File"]
    null_counts = df_merged[phase2_cols].isnull().sum()
    
    if null_counts.sum() > 0:
        print(f"\n  Null values found in Phase 2 variables:")
        for col, null_count in null_counts.items():
            if null_count > 0:
                print(f"   {col}: {null_count} nulls")
    else:
        print(f"\n No null values - perfect merge!")
    
    # Save merged dataset
    output_file = "final_comprehensive_dataset.csv"
    df_merged.to_csv(output_file, index=False, encoding='utf-8-sig')
    
    print(f"\n Merged dataset saved: {output_file}")
    
    # Create final summary
    summary = {
        "merge_complete": True,
        "phase1_file": "fully_automated_medical_data.csv",
        "phase2_file": "phase2_new_variables.csv", 
        "output_file": output_file,
        "total_records": len(df_merged),
        "total_columns": len(df_merged.columns),
        "phase1_columns": len(df_phase1.columns),
        "phase2_columns": len(df_phase2.columns) - 1,  # -1 for File column
        "common_files": len(common_files),
        "successful_merges": len(common_files),
        "data_completeness": {
            "phase1_records": len(df_phase1),
            "phase2_records": len(df_phase2),
            "final_records": len(df_merged),
            "no_data_loss": len(df_merged) == len(df_phase1)
        }
    }
    
    # Show column breakdown
    phase1_only_cols = [col for col in df_phase1.columns if col not in df_phase2.columns]
    phase2_only_cols = [col for col in df_phase2.columns if col != "File"]
    
    print(f"\n Column breakdown:")
    print(f"   Phase 1 original: {len(phase1_only_cols)} columns")
    print(f"   Phase 2 new: {len(phase2_only_cols)} columns") 
    print(f"   Total final: {len(df_merged.columns)} columns")
    
    # Show sample of new variables in final dataset
    print(f"\n Sample Phase 2 variables in final dataset:")
    sample_phase2_cols = phase2_only_cols[:6]
    for col in sample_phase2_cols:
        sample_val = df_merged[col].iloc[0] if len(df_merged) > 0 else "N/A"
        print(f"   {col}: {sample_val}")
    
    # Save summary
    import json
    with open("final_merge_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print(f"\n Merge summary saved: final_merge_summary.json")
    
    print(f"\n SUCCESS! Your comprehensive dataset is ready for SPSS analysis!")
    print(f" File: {output_file}")
    print(f" Total variables: {len(df_merged.columns)}")
    print(f" Phase 1 variables: {len(phase1_only_cols)}")  
    print(f" Phase 2 variables: {len(phase2_only_cols)}")
    print(f" Records: {len(df_merged)}")
    
    return df_merged

if __name__ == "__main__":
    main()