import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv('matches_features.csv', parse_dates=['date'])

feature_cols = ['home_avg_goals_for', 'home_avg_goals_against', 'home_form_win_rate',
                'away_avg_goals_for', 'away_avg_goals_against', 'away_form_win_rate',
                'home_h2h_win_rate', 'home_h2h_draw_rate',
                'away_h2h_win_rate', 'away_h2h_draw_rate']

print(df.shape)
print(df['date'].min(), df['date'].max())


train = df[df['date'].dt.year < 2022]
test = df[df['date'].dt.year >= 2022]

X_train, y_train = train[feature_cols], train['target']
X_test, y_test = test[feature_cols], test['target']

print('train size:', X_train.shape, 'test size:', X_test.shape)

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    random_state=42,
    class_weight='balanced'
)
model.fit(X_train, y_train)
print('model trained')


"This runs the trained model on the 4,632 test matches it never saw during training, then compares its guesses (preds) "
"against what actually happened (y_test). classification_report breaks accuracy down per outcome (H/D/A) "
"instead of one overall number — important since, as you saw earlier, draws are rarer, so a model could look "
"decent overall while being terrible specifically at predicting draws. The confusion matrix shows exactly which "
"outcomes get mixed up with which (e.g., how often an actual draw gets predicted as a home win"
preds = model.predict(X_test)

print('Accuracy:', accuracy_score(y_test, preds))
print(classification_report(y_test, preds))
print(confusion_matrix(y_test, preds, labels=model.classes_))
print('class order:', model.classes_)


"checks the accuracy without machine learning"
majority_class = y_train.value_counts().idxmax()
naive_acc = (y_test == majority_class).mean()
print(f"Naive baseline (always guess '{majority_class}'):", naive_acc)


"This writes the trained model to disk as a file, so the Streamlit app "
"can load it instantly later instead of retraining every time someone opens the site."
joblib.dump(model, 'model.joblib')
joblib.dump(feature_cols, 'feature_cols.joblib')
print('saved model.joblib and feature_cols.joblib')

