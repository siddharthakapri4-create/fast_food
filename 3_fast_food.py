"""Fast Food dataset: cleaning + answers to the 10 questions. Data file: fastfood.csv
Run: DATA=/path/to/folder python 3_fast_food.py"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, os
D = os.environ.get('DATA', '.')          # folder containing the data files
n  = lambda s: (s - s.min()) / (s.max() - s.min())   # min-max scaling 0..1
pr = lambda s: s.rank(pct=True)                      # percentile rank 0..1

def show(num, title, res, col):
    """Print the result table and save a bar chart as q<num>.png"""
    print(f"\n=== Q{num}. {title} ===\n{res.head(20).to_string(index=False)}")
    ax = res.set_index(res.columns[0])[col if isinstance(col, list) else [col]].plot.barh(figsize=(9, 5), color=COLOR)
    ax.invert_yaxis(); ax.set_title(f"Q{num}. {title}"); plt.tight_layout(); plt.savefig(f"q{num}.png", dpi=120); plt.close()
COLOR = '#E4572E'

# ---------------- CLEANING ----------------
ff = pd.read_csv(f'{D}/fastfood.csv'); ff['restaurant'] = ff.restaurant.str.strip()
ff['Salad'] = np.where(ff['item'].str.contains('salad', case=False), 'Salad', 'Other')

# ---------------- QUESTIONS ----------------

# Q1. Which restaurant has the highest number of food items?
res = ff.restaurant.value_counts().reset_index()
res.columns = ['restaurant','Items']
show(1, 'Restaurant with the most items', res, ['Items'])

# Q2. Which food items have the most calories? Top 10.
res = ff.nlargest(10, 'calories')[['item','restaurant','calories']]
show(2, 'Top 10 highest-calorie items', res, ['calories'])

# Q3. What is the average calorie count of items for each restaurant?
res = ff.groupby('restaurant').calories.mean().round(0).sort_values(ascending=False).reset_index()
show(3, 'Average calories by restaurant', res, ['calories'])

# Q4. Which restaurant offers items with the highest average protein?
res = ff.groupby('restaurant').protein.mean().round(1).sort_values(ascending=False).reset_index()
show(4, 'Average protein by restaurant', res, ['protein'])

# Q5. Which restaurant has the highest average total fat and which the lowest?
res = ff.groupby('restaurant').total_fat.mean().round(1).sort_values(ascending=False).reset_index()
show(5, 'Total fat: highest vs lowest', res, ['total_fat'])

# Q6. Which items contain the most sugar, and how many calories do they have?
res = ff.nlargest(10, 'sugar')[['item','restaurant','sugar','calories']]
show(6, 'Highest-sugar items and their calories', res, ['sugar'])

# Q7. How does item type (salad or other) affect calories, fat, carbs and protein?
# 'salad' column is 'Other' for every row, so type is derived from the item name
res = ff.groupby('Salad')[['calories','total_fat','total_carb','protein']].mean().round(1).T.reset_index()
show(7, 'Salad vs other items', res, ['Other', 'Salad'])

# Q8. Which restaurant offers the best combination of low calories and high protein?
g = ff.groupby('restaurant')[['calories','protein']].sum()
res = pd.DataFrame({'Avg_Cal': ff.groupby('restaurant').calories.mean(), 'Avg_Prot': ff.groupby('restaurant').protein.mean(),
      'Prot_per_100kcal': (g.protein/g.calories*100)}).round(1).sort_values('Prot_per_100kcal', ascending=False).reset_index()
show(8, 'Low calories + high protein', res, ['Prot_per_100kcal'])

# Q9. Identify the 10 least healthy items using a Health Risk Score.
dv = {'calories':2000,'total_fat':78,'sat_fat':20,'trans_fat':2,'cholesterol':300,'sodium':2300}   # daily-value limits
ff['HRS'] = sum(ff[c]/v for c,v in dv.items()) / len(dv) * 100
res = ff.nlargest(10,'HRS')[['item','restaurant','HRS','calories']].round(1)
show(9, '10 least healthy items (Health Risk Score)', res, ['HRS'])

# Q10. Compare nutritional profiles and decide which restaurant has the healthiest menu (own scoring system).
g = ff.groupby('restaurant')[['calories','total_fat','sugar','sodium','fiber','protein','vit_a','vit_c','calcium']].mean()
g['vit'] = g[['vit_a','vit_c','calcium']].mean(axis=1); g['vit'] = g.vit.fillna(g.vit.median())   # Burger King has no vitamin data -> median
g['Score'] = 100*(.20*(1-n(g.calories)) + .15*(1-n(g.total_fat)) + .10*(1-n(g.sugar)) + .20*(1-n(g.sodium))
              + .15*n(g.protein) + .10*n(g.fiber) + .10*n(g.vit))
res = g.Score.round(1).sort_values(ascending=False).reset_index()
show(10, 'Healthiest restaurant menu overall', res, ['Score'])
