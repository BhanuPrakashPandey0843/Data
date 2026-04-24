
import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import shap
import lightgbm as lgb
from pathlib import Path

# --- GLOBAL STYLE SETTINGS ---
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

# Color Palette
COLORS = {
    'Blue': '#1f77b4',
    'Orange': '#ff7f0e',
    'Green': '#2ca02c',
    'Red': '#d62728',
    'Purple': '#9467bd'
}
CLASS_COLORS = ['#d62728', '#ff7f0e', '#2ca02c'] # Red (Unsafe), Orange (Permissible), Green (Safe)
CLASS_LABELS = ["Unsafe", "Permissible", "Safe"]

OUTPUT_DIR = Path("outputs/figures_ieee")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def save_fig(name):
    plt.savefig(OUTPUT_DIR / f"{name}.png", bbox_inches='tight', dpi=300)
    plt.savefig(OUTPUT_DIR / f"{name}.pdf", bbox_inches='tight')
    plt.close()

# --- LOAD DATA ---
def load_metrics():
    models = ['logreg', 'rf', 'svm', 'xgb', 'lgbm']
    display_names = ['LogReg', 'RF', 'SVM', 'XGBoost', 'LightGBM']
    metrics_data = []
    
    for m, name in zip(models, display_names):
        with open(f"outputs/{m}_metrics.json", 'r') as f:
            data = json.load(f)
            if m == 'svm':
                # SVM has linear and rbf, we use linear as primary per report
                test_acc = data['model_comparison']['linear']['test']['accuracy']
                test_f1 = data['model_comparison']['linear']['test']['f1_macro']
                train_f1 = data['model_comparison']['linear']['train']['f1_macro']
            else:
                test_acc = data['test']['accuracy']
                test_f1 = data['test']['f1_macro']
                train_f1 = data['train']['f1_macro']
            
            metrics_data.append({
                'Model': name,
                'Accuracy': test_acc,
                'F1-macro': test_f1,
                'Train F1': train_f1,
                'Gap': train_f1 - test_f1
            })
    return pd.DataFrame(metrics_data)

df_metrics = load_metrics()

# --- FIG 1: MODEL COMPARISON ---
def plot_fig1():
    fig, ax = plt.subplots(figsize=(8, 6))
    x = np.arange(len(df_metrics))
    width = 0.35
    
    rects1 = ax.bar(x - width/2, df_metrics['Accuracy'], width, label='Accuracy', color=COLORS['Blue'])
    rects2 = ax.bar(x + width/2, df_metrics['F1-macro'], width, label='F1-macro', color=COLORS['Orange'])
    
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison (Test Set 2023)')
    ax.set_xticks(x)
    ax.set_xticklabels(df_metrics['Model'])
    ax.legend(loc='lower right')
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    ax.set_ylim(0.8, 1.0)
    
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.3f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)
    
    autolabel(rects1)
    autolabel(rects2)
    save_fig("fig_1_model_comparison")

# --- FIG 2: CONFUSION MATRIX (LightGBM) ---
def plot_fig2():
    with open("outputs/lgbm_metrics.json", 'r') as f:
        data = json.load(f)
        cm = np.array(data['test']['confusion_matrix'])
    
    # Absolute version
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS)
    plt.title('Confusion Matrix - LightGBM (Absolute)')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    save_fig("fig_2_confusion_matrix_abs")
    
    # Normalized version
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_norm, annot=True, fmt='.3f', cmap='Blues', 
                xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS)
    plt.title('Confusion Matrix - LightGBM (Normalized)')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    save_fig("fig_2_confusion_matrix_norm")

# --- FIG 3: FEATURE IMPORTANCE ---
def plot_fig3():
    df_imp = pd.read_csv("outputs/lgbm_shap_importance.csv").head(15)
    plt.figure(figsize=(8, 6))
    sns.barplot(x='mean_abs_shap', y='feature', data=df_imp, color=COLORS['Blue'])
    plt.title('Top 15 Features by Mean Absolute SHAP Value')
    plt.xlabel('Mean |SHAP Value|')
    plt.ylabel('Feature')
    plt.grid(axis='x', linestyle='--', alpha=0.3)
    save_fig("fig_3_feature_importance")

# --- FIG 4: SHAP SUMMARY BEESWARM (Re-training required for accurate plot) ---
def plot_fig4():
    # Re-train LightGBM to get SHAP values matrix
    train_df = pd.read_parquet("data/processed/final_train.parquet")
    test_df = pd.read_parquet("data/processed/final_test.parquet")
    
    X_train = train_df.drop(columns=['Label'])
    y_train = train_df['Label']
    X_test = test_df.drop(columns=['Label'])
    
    # Load best params
    with open("outputs/lgbm_metrics.json", 'r') as f:
        best_params = json.load(f)['best_params']
    
    model = lgb.LGBMClassifier(**best_params, random_state=42, n_jobs=-1, verbose=-1)
    model.fit(X_train, y_train)
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    # For multiclass, shap_values is a list. index 1 is usually 'Permissible'
    # Use index 1 or sum across classes? Usually for paper, we show one class or mean.
    # User asked for "Beeswarm plot".
    plt.figure(figsize=(10, 8))
    # We plot SHAP for the 'Permissible' class (index 1) as a representative
    if isinstance(shap_values, list):
        shap.summary_plot(shap_values[1], X_test, show=False)
    else:
        # Newer SHAP versions might return (n_samples, n_features, n_classes)
        shap.summary_plot(shap_values[:,:,1], X_test, show=False)
        
    plt.title('SHAP Summary Plot (Class: Permissible)')
    save_fig("fig_4_shap_summary")

# --- FIG 5: WQI DISTRIBUTION ---
def plot_fig5():
    df_2023 = pd.read_parquet("data/processed/labeled_2023_with_wqi.parquet")
    plt.figure(figsize=(8, 6))
    sns.histplot(df_2023['WQI'], bins=50, kde=True, color=COLORS['Blue'])
    
    plt.axvline(50, color='green', linestyle='--', label='Safe (<50)')
    plt.axvline(100, color='red', linestyle='--', label='Unsafe (>100)')
    
    # Annotate regions
    plt.text(25, plt.ylim()[1]*0.9, 'Safe', color='green', fontweight='bold', ha='center')
    plt.text(75, plt.ylim()[1]*0.9, 'Permissible', color='orange', fontweight='bold', ha='center')
    plt.text(150, plt.ylim()[1]*0.9, 'Unsafe', color='red', fontweight='bold', ha='center')
    
    plt.title('Distribution of Water Quality Index (WQI) - 2023 Dataset')
    plt.xlabel('WQI Value')
    plt.ylabel('Frequency')
    plt.legend()
    plt.xlim(0, 300) # Limit for clarity
    save_fig("fig_5_wqi_distribution")

# --- FIG 6: TRAIN-TEST GAP ---
def plot_fig6():
    plt.figure(figsize=(8, 6))
    sns.barplot(x='Model', y='Gap', data=df_metrics, color=COLORS['Red'])
    plt.title('Generalization Gap (Train F1 - Test F1)')
    plt.ylabel('F1-score Difference')
    plt.grid(axis='y', linestyle='--', alpha=0.3)
    
    for i, gap in enumerate(df_metrics['Gap']):
        plt.text(i, gap + 0.001, f'{gap:.4f}', ha='center', va='bottom')
    
    save_fig("fig_6_train_test_gap")

# --- FIG 7: SPATIAL MAP ---
def plot_fig7():
    df_2023 = pd.read_parquet("data/processed/labeled_2023_with_wqi.parquet")
    
    # Filter out coordinate outliers for visualization
    # India approx: Lat [5, 40], Lon [65, 100]
    mask_lat = (df_2023['Latitude'] >= 5) & (df_2023['Latitude'] <= 40)
    mask_lon = (df_2023['Longitude'] >= 65) & (df_2023['Longitude'] <= 100)
    df_plot = df_2023[mask_lat & mask_lon].copy()
    
    plt.figure(figsize=(10, 8))
    
    for label, color, name in zip([0, 1, 2], CLASS_COLORS, CLASS_LABELS):
        mask = df_plot['Label'] == label
        plt.scatter(df_plot.loc[mask, 'Longitude'], df_plot.loc[mask, 'Latitude'], 
                    c=color, label=name, s=5, alpha=0.6)
    
    plt.title('Spatial Distribution of Groundwater Quality (2023)')
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.legend(markerscale=3)
    plt.grid(linestyle=':', alpha=0.5)
    save_fig("fig_7_spatial_map")

# --- FIG 8: PIPELINE DIAGRAM ---
def plot_fig8():
    from matplotlib.patches import FancyBboxPatch, Arrow
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis('off')
    
    steps = [
        "Raw Data\n(CGWB)", 
        "Data Cleaning\n& Standardization", 
        "WQI Labeling\n(BIS/CPCB)", 
        "Feature Scaling\n& Imputation", 
        "Model Training\n(Temporal Split)", 
        "Evaluation\n& Explainability"
    ]
    
    x_start = 5
    width = 12
    spacing = 15
    
    for i, step in enumerate(steps):
        x = x_start + i * spacing
        y = 15
        box = FancyBboxPatch((x, y), width, 10, boxstyle="round,pad=0.3", 
                             ec="black", fc="#e1f5fe", lw=1.5)
        ax.add_patch(box)
        ax.text(x + width/2, y + 5, step, ha='center', va='center', fontsize=9, fontweight='bold')
        
        if i < len(steps) - 1:
            ax.arrow(x + width + 0.5, y + 5, spacing - width - 1, 0, 
                     head_width=2, head_length=1.5, fc='black', ec='black')
            
    plt.title("Methodological Data Pipeline", fontsize=14, y=1.1)
    save_fig("fig_8_pipeline")

# --- MAIN ---
if __name__ == "__main__":
    print("Generating Figure 1...")
    plot_fig1()
    print("Generating Figure 2...")
    plot_fig2()
    print("Generating Figure 3...")
    plot_fig3()
    print("Generating Figure 4...")
    plot_fig4()
    print("Generating Figure 5...")
    plot_fig5()
    print("Generating Figure 6...")
    plot_fig6()
    print("Generating Figure 7...")
    plot_fig7()
    print("Generating Figure 8...")
    plot_fig8()
    
    # Create figures_list.txt
    with open("outputs/figures_ieee/figures_list.txt", 'w') as f:
        f.write("Figure 1: Model Performance Comparison\nComparison of Accuracy and F1-macro across all tested ML models on the 2023 test set.\n\n")
        f.write("Figure 2: Confusion Matrix (LightGBM)\nDetailed classification performance for the best-performing model (LightGBM), showing both absolute counts and normalized rates.\n\n")
        f.write("Figure 3: Feature Importance (Top 15)\nRanking of hydrochemical parameters by their mean absolute SHAP values, identifying NO3 and TH as primary drivers.\n\n")
        f.write("Figure 4: SHAP Summary Plot\nBeeswarm plot illustrating the directional impact of feature values on the classification probability for the 'Permissible' class.\n\n")
        f.write("Figure 5: WQI Distribution Histogram\nFrequency distribution of the computed Water Quality Index for the 2023 dataset, with thresholds for Safe, Permissible, and Unsafe classes.\n\n")
        f.write("Figure 6: Train vs Test Performance Gap\nVisualization of model generalization by showing the difference between training and testing F1-scores.\n\n")
        f.write("Figure 7: Spatial Distribution Map\nGeospatial mapping of groundwater samples in 2023, color-coded by their predicted water quality class.\n\n")
        f.write("Figure 8: Methodological Data Pipeline\nHigh-level architectural overview of the end-to-end research workflow from raw data to final evaluation.\n")
    
    print("All figures generated successfully in outputs/figures_ieee/")
