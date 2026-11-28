import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix
)

# Thiết lập font chữ hỗ trợ tiếng Việt cho biểu đồ
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# ==========================================
# 1. ĐỌC DỮ LIỆU VÀ THỐNG KÊ MÔ TẢ (CHƯƠNG 2)
# ==========================================
df = pd.read_csv('input.csv')

print("Kích thước dữ liệu:", df.shape)
print("\nSố lượng giá trị khuyết thiếu:\n", df.isnull().sum())
print("\nThống kê mô tả:\n", df.describe().T[['mean', 'std', 'min', '50%', 'max']].round(2))
print("\nPhân phối biến mục tiêu:\n", df['trang_thai_tu_vong'].value_counts())

# Vẽ Hình 2.1: Phân phối lớp mục tiêu
plt.figure(figsize=(6, 4.5))
ax = sns.countplot(x='trang_thai_tu_vong', data=df, palette=['#3498db', '#e74c3c'])
plt.title('Phân phối biến mục tiêu (Trạng thái tử vong)', fontsize=12, fontweight='bold')
plt.xlabel('Trạng thái (0: Sống sót, 1: Tử vong)', fontsize=10)
plt.ylabel('Số lượng bệnh nhân', fontsize=10)
for p in ax.patches:
    count = int(p.get_height())
    pct = 100 * count / len(df)
    ax.annotate(f'{count} ({pct:.2f}%)', (p.get_x() + p.get_width() / 2., count),
                ha='center', va='bottom', fontsize=10, fontweight='bold')
plt.tight_layout()
plt.savefig('hinh_2_1_phan_phoi_nhan.png', dpi=300)
plt.close()

# Vẽ Hình 2.2: Ma trận tương quan Pearson
plt.figure(figsize=(10, 8))
corr = df.corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, square=True, linewidths=0.5)
plt.title('Ma trận hệ số tương quan Pearson giữa các thuộc tính', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('hinh_2_2_ma_tran_tuong_quan.png', dpi=300)
plt.close()

# ==========================================
# 2. TIỀN XỬ LÝ VÀ CHIA TẬP DỮ LIỆU
# ==========================================
X = df.drop('trang_thai_tu_vong', axis=1)
y = df['trang_thai_tu_vong']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Chuẩn hóa thang đo Z-score (chỉ fit trên tập Train để tránh rò rỉ dữ liệu)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# 3. KHỞI TẠO VÀ HUẤN LUYỆN 4 MÔ HÌNH (CHƯƠNG 3)
# ==========================================
models = {
    'KNN (K=5)': (KNeighborsClassifier(n_neighbors=5), True),
    'Decision Tree': (DecisionTreeClassifier(random_state=42), False),
    'Naive Bayes': (GaussianNB(), False),
    'Random Forest': (RandomForestClassifier(n_estimators=100, random_state=42), False)
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []
conf_matrices = {}
roc_data = {}

for name, (model, use_scaled) in models.items():
    X_tr = X_train_scaled if use_scaled else X_train
    X_te = X_test_scaled if use_scaled else X_test

    # Kiểm thử chéo 5-Fold trên tập huấn luyện
    cv_scores = cross_validate(model, X_tr, y_train, cv=cv, scoring=['accuracy', 'f1', 'roc_auc'])

    # Đo thời gian huấn luyện
    t0 = time.perf_counter()
    model.fit(X_tr, y_train)
    train_time_ms = (time.perf_counter() - t0) * 1000

    # Đo thời gian dự đoán trên tập kiểm thử
    t1 = time.perf_counter()
    y_pred = model.predict(X_te)
    pred_time_ms = (time.perf_counter() - t1) * 1000

    y_prob = model.predict_proba(X_te)[:, 1]
    train_acc = accuracy_score(y_train, model.predict(X_tr)) * 100

    results.append({
        'Thuật toán': name,
        'Train Acc (%)': round(train_acc, 2),
        'Test Acc (%)': round(accuracy_score(y_test, y_pred) * 100, 2),
        'Precision (%)': round(precision_score(y_test, y_pred) * 100, 2),
        'Recall (%)': round(recall_score(y_test, y_pred) * 100, 2),
        'F1-Score (%)': round(f1_score(y_test, y_pred) * 100, 2),
        'ROC-AUC (%)': round(roc_auc_score(y_test, y_prob) * 100, 2),
        '5-Fold CV Acc (%)': f"{cv_scores['test_accuracy'].mean()*100:.2f} ± {cv_scores['test_accuracy'].std()*100:.2f}",
        'Train (ms)': round(train_time_ms, 3),
        'Predict (ms)': round(pred_time_ms, 3)
    })

    conf_matrices[name] = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_data[name] = (fpr, tpr, roc_auc_score(y_test, y_prob))

results_df = pd.DataFrame(results)
print("\n=== BẢNG TỔNG HỢP KẾT QUẢ THỰC NGHIỆM ===")
print(results_df.to_string(index=False))

# ==========================================
# 4. VẼ CÁC BIỂU ĐỒ KẾT QUẢ (CHƯƠNG 3)
# ==========================================

# Hình 3.1: Biểu đồ cột so sánh các chỉ số đánh giá
metrics_to_plot = ['Test Acc (%)', 'Precision (%)', 'Recall (%)', 'F1-Score (%)', 'ROC-AUC (%)']
plot_df = results_df.melt(id_vars='Thuật toán', value_vars=metrics_to_plot,
                          var_name='Chỉ số', value_name='Giá trị (%)')

plt.figure(figsize=(10, 5.5))
sns.barplot(data=plot_df, x='Chỉ số', y='Giá trị (%)', hue='Thuật toán', palette='Set2')
plt.title('So sánh hiệu năng của bốn thuật toán trên tập kiểm thử', fontsize=12, fontweight='bold')
plt.ylim(0, 105)
plt.legend(title='Thuật toán', loc='upper right')
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('hinh_3_1_so_sanh_chi_so.png', dpi=300)
plt.close()

# Hình 3.2: Lưới 2x2 Ma trận nhầm lẫn
fig, axes = plt.subplots(2, 2, figsize=(9, 7.5))
axes = axes.ravel()
for idx, (name, cm) in enumerate(conf_matrices.items()):
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=axes[idx],
                xticklabels=['Sống sót (0)', 'Tử vong (1)'],
                yticklabels=['Sống sót (0)', 'Tử vong (1)'],
                annot_kws={'size': 13, 'weight': 'bold'})
    axes[idx].set_title(f'Ma trận nhầm lẫn - {name}', fontsize=11, fontweight='bold')
    axes[idx].set_xlabel('Nhãn dự đoán')
    axes[idx].set_ylabel('Nhãn thực tế')
plt.tight_layout()
plt.savefig('hinh_3_2_ma_tran_nham_lan.png', dpi=300)
plt.close()

# Hình 3.3: Đường cong ROC của 4 mô hình
plt.figure(figsize=(7.5, 6))
for name, (fpr, tpr, auc_val) in roc_data.items():
    plt.plot(fpr, tpr, linewidth=2, label=f'{name} (AUC = {auc_val*100:.2f}%)')
plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Phân loại ngẫu nhiên (AUC = 50.00%)')
plt.xlabel('Tỷ lệ dương tính giả (False Positive Rate)', fontsize=10)
plt.ylabel('Tỷ lệ dương tính thật (True Positive Rate)', fontsize=10)
plt.title('Đường cong ROC của bốn thuật toán trên tập kiểm thử', fontsize=12, fontweight='bold')
plt.legend(loc='lower right')
plt.grid(alpha=0.4)
plt.tight_layout()
plt.savefig('hinh_3_3_duong_cong_roc.png', dpi=300)
plt.close()

# Hình 3.4: Độ quan trọng của đặc trưng từ Random Forest
rf_model = models['Random Forest'][0]
importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=True)

plt.figure(figsize=(8.5, 5.5))
importances.plot(kind='barh', color='#2ecc71', edgecolor='black')
plt.title('Mức độ quan trọng của các đặc trưng theo Random Forest', fontsize=12, fontweight='bold')
plt.xlabel('Trọng số giảm độ hỗn tạp trung bình (Gini Importance)', fontsize=10)
plt.grid(axis='x', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('hinh_3_4_do_quan_trong_dac_trung.png', dpi=300)
plt.close()

print("\nĐã xuất thành công hình ảnh")