import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MEDIA_DIR = PROJECT_ROOT / "media"
MEDIA_DIR.mkdir(exist_ok=True)

def plot_histograms(df, columns, color='red', save_path=None):
    plt.figure(figsize=(12, 8))
    for i, col in enumerate(columns, 1):
        plt.subplot(3, 4, i)
        sns.histplot(df[col], bins=30, kde=True, color=color)
        plt.title(col)
        plt.xlabel('')
        plt.ylabel('')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(MEDIA_DIR / save_path, dpi=300, bbox_inches="tight")
    plt.show()

def plot_red_white_comparison(df, numeric_cols, type_col="type", save_path=None):
    n_cols = 4
    n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
    plt.figure(figsize=(n_cols * 5, n_rows * 4))

    for i, col in enumerate(numeric_cols, 1):
        plt.subplot(n_rows, n_cols, i)

        red = df[df[type_col] == 'red'][col]
        white = df[df[type_col] == 'white'][col]

        plt.hist(red, bins=30, alpha=0.5, label='Red wine')
        plt.hist(white, bins=30, alpha=0.5, label='White wine')

        plt.title(col)
        plt.legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(MEDIA_DIR / save_path, dpi=300, bbox_inches="tight")
    plt.show()


def plot_correlation(df, save_path=None):
    numeric_df = df.select_dtypes(include='number')

    plt.figure(figsize=(12, 9))
    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap='coolwarm'
    )
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    if save_path:
        plt.savefig(MEDIA_DIR / save_path, dpi=300, bbox_inches="tight")
    plt.show()

def plot_confusion_matrix(cm, title='Confusion Matrix', labels=["0", "1"], cmap='Blues'):
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap,
                xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.show()

def plot_metrics(conf_matrix, y_test, y_score):
    fpr, tpr, thresholds = roc_curve(y_test, y_score)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')

    plt.subplot(1,2,2)
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0,1], [0,1], 'k--', lw=1, label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()

def plot_logloss(logloss_history, title="Log Loss per Epoch"):
    plt.figure(figsize=(8,5))
    plt.plot(logloss_history, marker='o', linewidth=2)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Log Loss")
    plt.grid(True)
    plt.show()
    
def plot_multiple_confusion_matrices(models, model_names, X_test, y_test, labels=["0","1"], save_path=None):
    cmap_list = ['Blues', 'Greens', 'Oranges'][:len(models)]
    
    fig, axes = plt.subplots(1, len(models), figsize=(4*len(models),4.5))

    if len(models) == 1:
        axes = [axes]
    
    for i, model in enumerate(models):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, None]
        sns.heatmap(cm_percent, annot=cm, fmt='d', cmap=cmap_list[i],
                    xticklabels=labels, yticklabels=labels,
                    ax=axes[i], cbar=False, linewidths=0.5, linecolor='gray')
        axes[i].set_title(model_names[i], fontsize=14)
        axes[i].set_xlabel("Predicted")
        axes[i].set_ylabel("Actual")
    
    plt.tight_layout()
    if save_path:
        plt.savefig(MEDIA_DIR / save_path, dpi=300, bbox_inches="tight")
    plt.show()
