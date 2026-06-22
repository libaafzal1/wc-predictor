import pandas as pd
import numpy as np


df = pd.read_csv('results.csv')
df = df.dropna(subset=['home_score', 'away_score'])
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date').reset_index(drop=True)
df['match_id'] = df.index
print(df.head())
print(df.shape)

home = df[['match_id', 'date', 'home_team', 'away_team', 'home_score', 'away_score']].rename(
    columns={'home_team': 'team', 'away_team': 'opponent',
             'home_score': 'goals_for', 'away_score': 'goals_against'})
home['is_home'] = 1

away = df[['match_id', 'date', 'home_team', 'away_team', 'home_score', 'away_score']].rename(
    columns={'away_team': 'team', 'home_team': 'opponent',
             'away_score': 'goals_for', 'home_score': 'goals_against'})
away['is_home'] = 0

long_df = pd.concat([home, away], ignore_index=True)
long_df = long_df.sort_values(['team', 'date']).reset_index(drop=True)

print(long_df.head(10))
print(long_df.shape)


long_df['win'] = (long_df['goals_for'] > long_df['goals_against']).astype(int)
long_df['draw'] = (long_df['goals_for'] == long_df['goals_against']).astype(int)

grouped = long_df.groupby('team')

grouped_pair = long_df.groupby(['team', 'opponent'])
long_df['h2h_win_rate'] = grouped_pair['win'].transform(
    lambda s: s.shift(1).rolling(10, min_periods=1).mean())
long_df['h2h_draw_rate'] = grouped_pair['draw'].transform(
    lambda s: s.shift(1).rolling(10, min_periods=1).mean())

long_df['avg_goals_for'] = grouped['goals_for'].transform(
    lambda s: s.shift(1).rolling(5, min_periods=1).mean())
long_df['avg_goals_against'] = grouped['goals_against'].transform(
    lambda s: s.shift(1).rolling(5, min_periods=1).mean())
long_df['form_win_rate'] = grouped['win'].transform(
    lambda s: s.shift(1).rolling(5, min_periods=1).mean())

print(long_df[long_df['team'] == 'England'].head(10))


home_feats = long_df[long_df['is_home'] == 1][
    ['match_id', 'avg_goals_for', 'avg_goals_against', 'form_win_rate', 'h2h_win_rate', 'h2h_draw_rate']
].rename(columns={
    'avg_goals_for': 'home_avg_goals_for',
    'avg_goals_against': 'home_avg_goals_against',
    'form_win_rate': 'home_form_win_rate',
    'h2h_win_rate': 'home_h2h_win_rate',
    'h2h_draw_rate': 'home_h2h_draw_rate'})

away_feats = long_df[long_df['is_home'] == 0][
    ['match_id', 'avg_goals_for', 'avg_goals_against', 'form_win_rate', 'h2h_win_rate', 'h2h_draw_rate']
].rename(columns={
    'avg_goals_for': 'away_avg_goals_for',
    'avg_goals_against': 'away_avg_goals_against',
    'form_win_rate': 'away_form_win_rate',
    'h2h_win_rate': 'away_h2h_win_rate',
    'h2h_draw_rate': 'away_h2h_draw_rate'})

df = df.merge(home_feats, on='match_id').merge(away_feats, on='match_id')

df['target'] = np.where(df['home_score'] > df['away_score'], 'H',
                np.where(df['home_score'] < df['away_score'], 'A', 'D'))

print(df.head(10))
print(df.shape)
print(df['target'].value_counts())

feature_cols = ['home_avg_goals_for', 'home_avg_goals_against', 'home_form_win_rate',
                'away_avg_goals_for', 'away_avg_goals_against', 'away_form_win_rate',
                'home_h2h_win_rate', 'home_h2h_draw_rate',
                'away_h2h_win_rate', 'away_h2h_draw_rate']

df = df.dropna(subset=feature_cols)
print('after dropping rows with no history:', df.shape)

df.to_csv('matches_features.csv', index=False)
print('saved matches_features.csv')

def last_n_stats(group):
    tail = group.tail(5)
    return pd.Series({
        'avg_goals_for': tail['goals_for'].mean(),
        'avg_goals_against': tail['goals_against'].mean(),
        'form_win_rate': tail['win'].mean()
    })

current_form = long_df.groupby('team').apply(last_n_stats).reset_index()
print(current_form.head(10))
print(current_form.shape)

current_form.to_csv('team_current_form.csv', index=False)
print('saved team_current_form.csv')

def last_n_h2h(group):
    tail = group.tail(10)
    return pd.Series({
        'h2h_win_rate': tail['win'].mean(),
        'h2h_draw_rate': tail['draw'].mean()
    })

h2h_current = long_df.groupby(['team', 'opponent']).apply(last_n_h2h).reset_index()
print(h2h_current.head(10))
print(h2h_current.shape)

h2h_current.to_csv('team_h2h_current.csv', index=False)
print('saved team_h2h_current.csv')