from flask import Flask, render_template, request
import pandas as pd
import joblib
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

vectorizer = joblib.load('destination_vectorizer.joblib')
df = pd.read_csv('destination_metadata.csv')
feature_matrix = vectorizer.transform(df['combined_features'])

regions = sorted(df['Region'].dropna().unique())
categories = sorted(df['Category'].dropna().unique())
accessibilities = sorted(df['Accessibility'].dropna().unique())

@app.route('/', methods=['GET', 'POST'])
def index():
    recommendation = None
    if request.method == 'POST':
        region = request.form.get('region', '')
        category = request.form.get('category', '')
        accessibility = request.form.get('accessibility', '')
        query = f"{region} {category} {accessibility}".strip()
        query_vec = vectorizer.transform([query])
        sim_scores = cosine_similarity(query_vec, feature_matrix).flatten()
        best_idx = sim_scores.argmax()
        result = df.iloc[best_idx][['Destination Name', 'State', 'Region', 'Category',
                                    'Popular Attraction', 'Accessibility', 'Nearest Airport', 'Nearest Railway Station']]
        recommendation = result.to_dict()
    return render_template('index.html', recommendation=recommendation,
                           regions=regions, categories=categories, accessibilities=accessibilities)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
