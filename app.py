from flask import Flask, render_template, request
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, r2_score

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    results = {}

    if request.method == "POST":

        file = request.files["file"]
        task_type = request.form["task_type"]
        model_name = request.form["model_name"]
        test_size = float(request.form["test_size"])

        df = pd.read_csv(file)

        X_columns = request.form.getlist("features")
        y_column = request.form["target"]

        if len(X_columns) == 0:
            results["error"] = "Select at least one feature."
            return render_template("index.html", results=results)

        if y_column in X_columns:
            results["error"] = "Target cannot be in features."
            return render_template("index.html", results=results)

        X = df[X_columns]
        y = df[y_column]

        X = pd.get_dummies(X)

        try:
            if task_type == "Classification":

                if y.nunique() > 20:
                    results["error"] = "Too many unique target values for classification."
                    return render_template("index.html", results=results)

                if y.dtype == "object":
                    le = LabelEncoder()
                    y = le.fit_transform(y)

                if model_name == "GaussianNB":
                    model = GaussianNB()
                elif model_name == "MultinomialNB":
                    if (X < 0).any().any():
                        results["error"] = "MultinomialNB requires non-negative features."
                        return render_template("index.html", results=results)
                    model = MultinomialNB()
                else:
                    model = BernoulliNB()

            else:

                if not np.issubdtype(y.dtype, np.number):
                    results["error"] = "Target must be numeric for regression."
                    return render_template("index.html", results=results)

                model = LinearRegression()

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )

            model.fit(X_train, y_train)

            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)

            if task_type == "Classification":
                results["train_score"] = round(
                    accuracy_score(y_train, y_train_pred), 4
                )
                results["test_score"] = round(
                    accuracy_score(y_test, y_test_pred), 4
                )
            else:
                results["train_score"] = round(
                    r2_score(y_train, y_train_pred), 4
                )
                results["test_score"] = round(
                    r2_score(y_test, y_test_pred), 4
                )

        except Exception as e:
            results["error"] = str(e)

    return render_template("index.html", results=results)

if __name__ == "__main__":
    app.run()