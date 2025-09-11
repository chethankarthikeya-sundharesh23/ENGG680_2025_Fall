#%%
# Import necessary libraries
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score

# Load the Iris dataset
iris = load_iris()
X = iris.data  # Features
y = iris.target  # Target labels (species)

# Split the dataset into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Define the pipeline with a scaler, PCA, and logistic regression
pipeline = Pipeline([
    ('scaler', StandardScaler()),  # Standardize the features
    ('pca', PCA()),  # Apply PCA
    ('classifier', LogisticRegression(max_iter=1000))  # Logistic Regression model
])

# Define the parameter grid for GridSearchCV
param_grid = {
    'pca__n_components': [2, 3, 4],  # Try different numbers of principal components
    'classifier__C': [0.01, 0.1, 1, 10]  # Regularization parameter for Logistic Regression
}

# Perform Grid Search with 5-fold cross-validation
grid_search = GridSearchCV(pipeline, param_grid, cv=5, n_jobs=-1)
grid_search.fit(X_train, y_train)

# Get the best parameters and estimator
print("Best Parameters:", grid_search.best_params_)

# Make predictions on the test set
y_pred = grid_search.predict(X_test)

# Evaluate the model
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Accuracy Score:", accuracy_score(y_test, y_pred))