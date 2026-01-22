import numpy as np
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, roc_auc_score

def train_and_evaluate(X, y):
    """
    Trains and evaluates KNN and SVM models strictly following the paper's protocol.
    
    Args:
        X (np.ndarray): Feature matrix.
        y (np.ndarray): Labels.
    """
    
    # Define models and grids
    # 1. KNN
    knn_pipe = Pipeline([
        ('scaler', StandardScaler()), 
        ('knn', KNeighborsClassifier())
    ])
    
    knn_params = {
        'knn__n_neighbors': [3, 5, 7, 9, 11, 15],
        'knn__weights': ['uniform', 'distance']
    }
    
    # 2. SVM
    svm_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(probability=True, kernel='rbf', class_weight='balanced')) 
    ])
    
    svm_params = {
        'svm__C': [0.1, 1, 10, 100],
        'svm__gamma': ['scale', 'auto', 0.1, 0.01, 0.001]
    }
    
    models = [
        ('K-Nearest Neighbors', knn_pipe, knn_params),
        ('Support Vector Machine', svm_pipe, svm_params)
    ]
    
    results = {}
    
    # Stratified 10-Fold CV
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    
    print("-" * 60)
    print(f"{'Model':<25} | {'Metric':<15} | {'Score_Mean':<10} | {'Score_Std':<10}")
    print("-" * 60)
    
    for name, pipeline, params in models:
        
        clf = GridSearchCV(pipeline, params, cv=5, scoring='f1_macro', n_jobs=-1)
        
        f1_scores = []
        auc_scores = []
        
        for train_idx, test_idx in cv.split(X, y):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Fit GridSearch on Train
            clf.fit(X_train, y_train)
            best_model = clf.best_estimator_
            
            # Predict
            y_pred = best_model.predict(X_test)
            y_proba = best_model.predict_proba(X_test)
            
            # Metrics
            f1 = f1_score(y_test, y_pred, average='macro')
            
            # AUC (Handle multiclass)
            try:
                auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='macro')
            except ValueError:
                auc = 0.5 
                
            f1_scores.append(f1)
            auc_scores.append(auc)
            
        print(f"{name:<25} | {'F1 (Macro)':<15} | {np.mean(f1_scores):.4f}     | {np.std(f1_scores):.4f}")
        print(f"{name:<25} | {'ROC-AUC':<15}    | {np.mean(auc_scores):.4f}     | {np.std(auc_scores):.4f}")
        print("-" * 60)
        
        results[name] = {'f1': f1_scores, 'auc': auc_scores}

    return results
