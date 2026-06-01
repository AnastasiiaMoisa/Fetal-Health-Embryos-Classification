import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report,
    ConfusionMatrixDisplay, f1_score, accuracy_score
)
from sklearn.preprocessing import PolynomialFeatures
from sklearn.decomposition import PCA


df = pd.read_csv('fetal_health.csv')
columns = [c for c in df.columns if c != 'fetal_health']

# df.info()
# print(df.duplicated().sum())
df = df.drop_duplicates()

#print(df.shape)
print(f"\nClass distribution:\n{df['fetal_health'].value_counts()}")

# Binarization
df['target'] = (df['fetal_health'] == 1).astype(int)
print(f"\nBinary target (1 = healthy, 0 = others):\n{df['target'].value_counts()}")

X = df[columns]
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# print(f"\nFor train: {X_train.shape[0]}")
# print(f"For test: {X_test.shape[0]}")

# Logistic Regression
lr_pipeline = Pipeline([
    ('scale', StandardScaler()),
    ('lr', LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000))
])
lr_pipeline.fit(X_train, y_train)
lr_preds = lr_pipeline.predict(X_test)

print("\nLOGISTIC REGRESSION")
print(f"Accuracy: {accuracy_score(y_test, lr_preds):.4f}")
print(f"F1-macro: {f1_score(y_test, lr_preds, average='macro'):.4f}")
print(classification_report(y_test, lr_preds, target_names=['Other', 'Healthy']))

# Decision Tree Classifier
dt_pipeline = Pipeline([
    ('scale', StandardScaler()),
    ('dt', DecisionTreeClassifier(random_state=42, class_weight='balanced'))
])
dt_pipeline.fit(X_train, y_train)
dt_preds = dt_pipeline.predict(X_test)

print("\nDECISION TREE CLASSIFICATION")
print(f"Accuracy: {accuracy_score(y_test, dt_preds):.4f}")
print(f"F1-macro: {f1_score(y_test, dt_preds, average='macro'):.4f}")
print(classification_report(y_test, dt_preds, target_names=['Інші', 'Здоровий']))

# Random Forest Classifier
rf_pipeline = Pipeline([
    ('scale', StandardScaler()),
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'))
])
rf_pipeline.fit(X_train, y_train)
rf_preds = rf_pipeline.predict(X_test)

print("\nRANDOM FOREST CLASSIFICATION")
print(f"Accuracy: {accuracy_score(y_test, rf_preds):.4f}")
print(f"F1-macro: {f1_score(y_test, rf_preds, average='macro'):.4f}")
print(classification_report(y_test, rf_preds, target_names=['Інші', 'Здоровий']))

# GridSearchCV
print("\nGridSearchCV")

# GridSearch for LogisticRegression
lr_pipe_gs = Pipeline([
    ('scale', MinMaxScaler()),
    ('lr', LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000))
])
search_space_lr = {
    'lr__C': np.logspace(-2, 2, num=8),
    'lr__penalty': ['l2'],
    'lr__fit_intercept': [True, False]
}
lr_grid = GridSearchCV(lr_pipe_gs, search_space_lr, scoring='f1_macro', cv=5, n_jobs=-1)
lr_grid.fit(X_train, y_train)
lr_best_preds = lr_grid.predict(X_test)

print(f"\nThe best parameters LR: {lr_grid.best_params_}")
print(f"F1-macro (before GridSearch): {f1_score(y_test, lr_preds, average='macro'):.4f}")
print(f"F1-macro (after GridSearch): {f1_score(y_test, lr_best_preds, average='macro'):.4f}")

# GridSearch for RandomForestClassifier
search_space_rf = {
    'max_depth': [4, 8, 16, None],
    'min_samples_leaf': [2, 4, 6],
    'n_estimators': [50, 100]
}
rf_base = RandomForestClassifier(random_state=42, class_weight='balanced')
rf_grid = GridSearchCV(rf_base, search_space_rf, scoring='f1_macro', cv=5, n_jobs=-1)
rf_grid.fit(X_train, y_train)
rf_best_preds = rf_grid.predict(X_test)

print(f"\nThe best parameters RF: {rf_grid.best_params_}")
print(f"F1-macro (before GridSearch): {f1_score(y_test, rf_preds, average='macro'):.4f}")
print(f"F1-macro (after GridSearch): {f1_score(y_test, rf_best_preds, average='macro'):.4f}")

# Choosing a feature
# Feature importance (DecisionTreeClassifier)
dt_feat = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
importances = pd.Series(dt_feat.feature_importances_, index=X_train.columns)
importances_sorted = importances.sort_values(ascending=False)

print("\nChoosing a feature\nThe most important features are:")
print(importances_sorted.head(10).to_string())

top_features = importances_sorted.head(10).index.tolist()
X_train_sel = X_train[top_features]
X_test_sel = X_test[top_features]

rf_selected = RandomForestClassifier(
    n_estimators=rf_grid.best_params_.get('n_estimators', 100),
    max_depth=rf_grid.best_params_.get('max_depth', 8),
    min_samples_leaf=rf_grid.best_params_.get('min_samples_leaf', 4),
    random_state=42, class_weight='balanced'
)
rf_selected.fit(X_train_sel, y_train)
rf_sel_preds = rf_selected.predict(X_test_sel)

print(f"\nF1-macro (all features): {f1_score(y_test, rf_best_preds, average='macro'):.4f}")
print(f"F1-macro (the most important): {f1_score(y_test, rf_sel_preds, average='macro'):.4f}")

# Polynomial Features (interaction between two key features)
key_feats = ['abnormal_short_term_variability', 'mean_value_of_short_term_variability']
poly = PolynomialFeatures(degree = 2, include_bias = False)
X_train_poly = poly.fit_transform(X_train[key_feats])
X_test_poly = poly.transform(X_test[key_feats])
print(f"\nPolynomial Features: {X_train_poly.shape[1]} (previously 2)")

print("PCA — Lower Dimensionality Projection")

# Selecting components
scaler_pca = MinMaxScaler()
X_train_scaled = scaler_pca.fit_transform(X_train)
X_test_scaled = scaler_pca.transform(X_test)

pca_full = PCA(random_state=42).fit(X_train_scaled)
cumvar = np.cumsum(pca_full.explained_variance_ratio_)
n_components_95 = np.argmax(cumvar >= 0.95) + 1
print(f"Components for 95% variance: {n_components_95} (with {X_train.shape[1]})")

# Model PCA
pca_pipeline = Pipeline([
    ('normalize', MinMaxScaler()),
    ('pca', PCA(n_components=n_components_95, random_state=42)),
    ('lr', LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000))
])
pca_pipeline.fit(X_train, y_train)
pca_preds = pca_pipeline.predict(X_test)

print(f"F1-macro (LR без PCA): {f1_score(y_test, lr_best_preds, average='macro'):.4f}")
print(f"F1-macro (LR з PCA):   {f1_score(y_test, pca_preds, average='macro'):.4f}\n")


results = {
    'Logistic Regression (baseline)':    f1_score(y_test, lr_preds, average='macro'),
    'Decision Tree (baseline)':           f1_score(y_test, dt_preds, average='macro'),
    'Random Forest (baseline)':         f1_score(y_test, rf_preds, average='macro'),
    'LR + GridSearch':                  f1_score(y_test, lr_best_preds, average='macro'),
    'RF + GridSearch':                  f1_score(y_test, rf_best_preds, average='macro'),
    'RF + Top-10 features':                f1_score(y_test, rf_sel_preds, average='macro'),
    'LR + PCA':                         f1_score(y_test, pca_preds, average='macro'),
}

for name, score in results.items():
    print(f"  {name:<40} F1-macro = {score:.4f}")

best_model_name = max(results, key=results.get)
print(f"\nThe best model: {best_model_name} (F1={results[best_model_name]:.4f})")


fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, (name, preds) in zip(axes, [
    ('Logistic Regression', lr_preds),
    ('Decision Tree', dt_preds),
    ('Random Forest', rf_preds)
]):
    cm = confusion_matrix(y_test, preds)
    ConfusionMatrixDisplay(cm, display_labels=['Other', 'Healthy']).plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(name)
plt.suptitle('Confusion Matrices')
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
importances_sorted.head(10).plot(kind='barh')
plt.title('Top-10 important features (Decision Tree)')
plt.xlabel('Importance')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

plt.figure(figsize=(9, 4))
plt.bar(results.keys(), results.values())
plt.xticks(rotation=30, ha='right')
plt.ylabel('F1-macro')
plt.title('Comparing models based on F1-macro')
plt.tight_layout()
plt.show()
