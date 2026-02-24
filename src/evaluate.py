import os
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, f1_score, accuracy_score, precision_score, recall_score
from data_loader import load_and_map_data, prepare_splits
from preprocessing import get_data_generators

def evaluate_model(model_path, data_dir):
    """
    Evaluates the model on the test set and generates performance metrics/plots.
    """
    # Load model
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Please train the model first.")
        return
    
    model = tf.keras.models.load_model(model_path)
    
    # Load data and get generators
    df = load_and_map_data(data_dir)
    _, _, test_df = prepare_splits(df)
    _, _, test_gen = get_data_generators(None, None, test_df)

    print(f"Evaluating on {len(test_df)} test images...")
    
    # Predictions
    y_true = test_df['label'].values
    y_pred_probs = model.predict(test_gen)
    y_pred = (y_pred_probs > 0.5).astype(int).flatten()

    # Metrics
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1 Score": f1_score(y_true, y_pred)
    }

    print("\nModel Performance Metrics:")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['Benign', 'Malignant']))

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Benign', 'Malignant'], yticklabels=['Benign', 'Malignant'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.savefig('models/confusion_matrix.png')
    plt.close()

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_pred_probs)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.savefig('models/roc_curve.png')
    plt.close()

    # Save metrics to text file
    with open('models/evaluation_results.txt', 'w') as f:
        f.write("Skin Cancer Detection Model Evaluation\n")
        f.write("======================================\n")
        for name, value in metrics.items():
            f.write(f"{name}: {value:.4f}\n")
        f.write("\nClassification Report:\n")
        f.write(classification_report(y_true, y_pred, target_names=['Benign', 'Malignant']))

    print("\nEvaluation complete. Results saved to 'models/' directory.")
    return metrics

if __name__ == "__main__":
    evaluate_model('models/skin_model.h5', 'data')
