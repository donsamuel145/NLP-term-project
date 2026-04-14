"""
Master Script - Run Complete Language Identification System
"""

import subprocess
import os
import sys

def print_header(message):
    print("\n" + "="*60)
    print(f"  {message}")
    print("="*60)

def run_command(command, description):
    print_header(description)
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    print(result.stdout)
    if result.stderr:
        print("Errors:", result.stderr)
    return result.returncode == 0

def main():
    print_header("KENYAN LANGUAGE IDENTIFICATION SYSTEM")
    print("Starting complete pipeline...")
    
    # Create directories
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('evaluation_results', exist_ok=True)
    
    # Step 1: Check data exists
    if not os.path.exists('data/dataset.csv'):
        print("\n❌ Dataset not found!")
        print("Please create 'data/dataset.csv' first.")
        return
    
    # Step 2: Preprocess data
    if not run_command("python src/preprocessing.py", "STEP 1: Data Preprocessing"):
        print("❌ Preprocessing failed")
        return
    
    # Step 3: Extract features and train models
    if not run_command("python src/model_training.py", "STEP 2: Model Training"):
        print("❌ Model training failed")
        return
    
    # Step 4: Evaluate models
    if not run_command("python src/evaluation.py", "STEP 3: Model Evaluation"):
        print("❌ Evaluation failed")
        return
    
    print_header("✅ ALL STEPS COMPLETED SUCCESSFULLY!")
    print("\n🎉 Your Language Identification System is ready!")
    print("\nTo launch the web app, run:")
    print("   cd app")
    print("   streamlit run app.py")
    
    # Ask to launch app
    response = input("\nLaunch web app now? (y/n): ")
    if response.lower() == 'y':
        os.chdir('app')
        subprocess.run(["streamlit", "run", "app.py"])

if __name__ == "__main__":
    main()