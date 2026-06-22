import streamlit as st
import pandas as pd
import joblib

model = joblib.load('model.joblib')
feature_cols = joblib.load('feature_cols.joblib')
team_form = pd.read_csv('team_current_form.csv')
team_h2h = pd.read_csv('team_h2h_current.csv')

st.title("World Cup Match Predictor")

teams = sorted(team_form['team'].unique())

col1, col2 = st.columns(2)
with col1:
    home_team = st.selectbox("Home team", teams, index=0)
with col2:
    away_team = st.selectbox("Away team", teams, index=1)

if st.button("Predict result", type="primary"):
    if home_team == away_team:
        st.warning("Pick two different teams.")
    else:
        home_stats = team_form[team_form['team'] == home_team].iloc[0]
        away_stats = team_form[team_form['team'] == away_team].iloc[0]

        home_h2h_row = team_h2h[(team_h2h['team'] == home_team) & (team_h2h['opponent'] == away_team)]
        away_h2h_row = team_h2h[(team_h2h['team'] == away_team) & (team_h2h['opponent'] == home_team)]

        home_h2h_win = home_h2h_row['h2h_win_rate'].iloc[0] if len(home_h2h_row) > 0 else 0.33
        home_h2h_draw = home_h2h_row['h2h_draw_rate'].iloc[0] if len(home_h2h_row) > 0 else 0.33
        away_h2h_win = away_h2h_row['h2h_win_rate'].iloc[0] if len(away_h2h_row) > 0 else 0.33
        away_h2h_draw = away_h2h_row['h2h_draw_rate'].iloc[0] if len(away_h2h_row) > 0 else 0.33

        row = pd.DataFrame([{
            'home_avg_goals_for': home_stats['avg_goals_for'],
            'home_avg_goals_against': home_stats['avg_goals_against'],
            'home_form_win_rate': home_stats['form_win_rate'],
            'away_avg_goals_for': away_stats['avg_goals_for'],
            'away_avg_goals_against': away_stats['avg_goals_against'],
            'away_form_win_rate': away_stats['form_win_rate'],
            'home_h2h_win_rate': home_h2h_win,
            'home_h2h_draw_rate': home_h2h_draw,
            'away_h2h_win_rate': away_h2h_win,
            'away_h2h_draw_rate': away_h2h_draw,
        }])[feature_cols]

        probs = model.predict_proba(row)[0]
        classes = model.classes_

        label_map = {'H': f"{home_team} win", 'D': "Draw", 'A': f"{away_team} win"}

        st.subheader("Prediction")
        results = sorted(zip(classes, probs), key=lambda x: -x[1])
        for cls, p in results:
            st.write(f"**{label_map[cls]}**")
            st.progress(float(p))
            st.caption(f"{p * 100:.1f}%")