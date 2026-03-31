import os
import mlflow
import shutil
import dagshub
import pickle
from pathlib import Path
from dotenv import load_dotenv

# Load args
# Calculate paths relative to this script
# this file is at Projects/MLOps/Jenkins/register_best_model.py
# Root is at Projects/MLOps/ (2 levels up)
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / '.env')

# Config
DAGSHUB_USERNAME = os.getenv('DAGSHUB_USERNAME', 'bassem.benhamed')
DAGSHUB_REPO = os.getenv('DAGSHUB_REPO_NAME', 'mlops-sep-25')
MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', f"https://dagshub.com/{DAGSHUB_USERNAME}/{DAGSHUB_REPO}.mlflow")
EXPERIMENT_NAME = "continuous_training_pipeline"

# Target path for the test script
# WARNING: test_fraud_scenario.py hardcodes 'Best_Fraud_LightGBM'. 
# We will use this directory even if the best model is not LightGBM to satisfy the test.
# Using BASE_DIR ensures we target the correct absolute path regardless of CWD.
DEST_DIR = BASE_DIR / "notebooks" / "model_registry" / "Best_Fraud_LightGBM"
DEST_PATH = DEST_DIR / "production.pkl"

def main():
    # Init
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    print(f"📡 Connecting to MLflow: {MLFLOW_TRACKING_URI}")
    
    # Get Experiment
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if not experiment:
        print(f"❌ Experiment '{EXPERIMENT_NAME}' not found.")
        return

    # Search Runs — get top 2 to enable relative comparison (CI-5)
    print("🔍 Searching for best model...")
    df = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="metrics.roc_auc > 0",
        order_by=["metrics.roc_auc DESC"],
        max_results=2
    )

    if df.empty:
        print("❌ No runs found.")
        return

    best_run = df.iloc[0]
    run_id = best_run.run_id
    model_name = best_run.get('params.model_name', 'Unknown')
    roc_auc = best_run['metrics.roc_auc']

    print(f"🏆 Best Run Found:")
    print(f"   - Run ID: {run_id}")
    print(f"   - Model: {model_name}")
    print(f"   - ROC-AUC: {roc_auc:.4f}")

    # CI-5: Relative model comparison — new model must not be >1% below the previous
    PROMOTION_MARGIN = 0.01
    if len(df) > 1:
        previous_auc = df.iloc[1]['metrics.roc_auc']
        print(f"📊 Previous model ROC-AUC: {previous_auc:.4f}")
        if roc_auc < previous_auc - PROMOTION_MARGIN:
            print(f"🚫 PROMOTION REFUSED: new model AUC ({roc_auc:.4f}) is more than 1% "
                  f"below previous AUC ({previous_auc:.4f}). Pipeline halted.")
            return
        print(f"✅ Promotion approved: {roc_auc:.4f} >= {previous_auc - PROMOTION_MARGIN:.4f}")
    else:
        print("ℹ️  No previous model found — promoting first available run.")

    # Register Model (Optional but requested)
    model_uri = f"runs:/{run_id}/model"
    reg_model_name = "Fraud_Detection_Production"
    try:
        print(f"📝 Registering model as '{reg_model_name}'...")
        mlflow.register_model(model_uri, reg_model_name)
    except Exception as e:
        print(f"⚠️ Registration warning: {e}")

    # Download Model for Testing/Deployment
    print(f"⬇️ Downloading model artifact to {DEST_PATH}...")
    
    # Ensure directory exists
    os.makedirs(DEST_DIR, exist_ok=True)
    
    # Download artifact to a temp location then move/rename
    local_path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="model/model.pkl")
    
    # Copy to the standardized 'production.pkl' location
    # Note: MLflow standard model artifact is often a directory or 'model.pkl' depending on logging
    # Here we assume standard logging which produces 'model.pkl' inside the artifact dir
    
    print(f"   - Artifact downloaded to: {local_path}")
    shutil.copy2(local_path, DEST_PATH)
    print(f"✅ Model saved to {DEST_PATH}")

if __name__ == "__main__":
    main()
