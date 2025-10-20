"""Run all experiments"""
import os
import subprocess
import time

configs = [
    "baseline",
    "no_query_expansion",
    "query_expansion_5",
    "no_llm",
    "temp_03",
    "temp_10"
]

print("="*60)
print("RUNNING ALL EXPERIMENTS")
print("="*60)

os.makedirs("outputs", exist_ok=True)

for i, config_name in enumerate(configs):
    print(f"\n{'='*60}")
    print(f"EXPERIMENT {i+1}/6: {config_name}")
    print(f"{'='*60}\n")
    
    config_path = f"experiments/configs/{config_name}.yaml"
    
    start_time = time.time()
    
    # Run experiment
    result = subprocess.run(
        ["python", "-m", "mas_survey.run", "--config", config_path],
        capture_output=False
    )
    
    elapsed = time.time() - start_time
    
    if result.returncode == 0:
        print(f"\n✓ {config_name} completed in {elapsed/60:.1f} minutes")
    else:
        print(f"\n❌ {config_name} FAILED!")
    
    print(f"\nProgress: {i+1}/6 experiments complete")

print("\n" + "="*60)
print("✓ ALL EXPERIMENTS COMPLETE!")
print("="*60)