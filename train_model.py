import pandas as pd # type: ignore
from sklearn.model_selection import train_test_split # pyright: ignore[reportMissingModuleSource]
from sklearn.tree import DecisionTreeClassifier # type: ignore

# Load the dataset
df = pd.read_csv('/content/kidney_disease.csv')

# Use the correct feature names
selected_features = [
    'bp', 'bu', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'al'
]

# Drop rows with missing values in the selected features or target
df = df.dropna(subset=selected_features + ['classification'])

# Features (X) and target (y)
X = df[selected_features]
y = df['classification'].replace({'ckd': 1, 'notckd': 0})

# If any of the selected features are not numeric, convert them
X = X.apply(pd.to_numeric, errors='coerce')
X = X.dropna()  # Remove rows where conversion failed
y = y.loc[X.index]  # Keep y in sync with X

# Split into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
dtc = DecisionTreeClassifier(max_depth=4, splitter='best', criterion='entropy')
dtc.fit(x_train, y_train)
# Save the model

