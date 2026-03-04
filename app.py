from flask import Flask, render_template, request, redirect, url_for, session
import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, r2_score

app = Flask(__name__)
app.secret_key = "supersecretkey"  # Required for session

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route("/", methods=["GET", "POST"])
def index():

    results = {}
    columns = None

    # Step 1: Upload CSV
    if request.method == "POST" and "file" in request.files:

        file = request.files["file"]
        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)

        df = pd.read_csv(filepath)

        session["filepath"] = filepath
        session["columns"] = df.columns.tolist()

        return redirect(url_for("index"))

    # Step 2: Train Model
    if request.method == "POST" and "train_model" in request.form:

        filepath = session.get("filepath")
        if not filepath:
            results["error"] = "Upload a dataset first."
            return render_template("index.html", results=results)

        df = pd.read_csv(filepath)

        X_columns = request.form.getlist("features")
        y_column = request.form["target"]
        task_type = request.form["task_type"]
        model_name = request.form["model_name"]
        test_size = float(request.form["test_size"])

        if not X_columns:
            results["error"] = "Select at least one feature."
            return render_template("index.html",
                                   columns=session["columns"],
                                   results=results)

        if y_column in X_columns:
            results["error"] = "Target cannot be in features."
            return render_template("index.html",
                                   columns=session["columns"],
                                   results=results)

        X = df[X_columns]
        y = df[y_column]

        X = pd.get_dummies(X)

        try:

            if task_type == "Classification":

                if y.nunique() > 20:
                    results["error"] = "Too many unique target values."
                    raise Exception()

                if y.dtype == "object":
                    le = LabelEncoder()
                    y = le.fit_transform(y)

                if model_name == "GaussianNB":
                    model = GaussianNB()
                elif model_name == "MultinomialNB":
                    if (X < 0).any().any():
                        results["error"] = "MultinomialNB requires non-negative features."
                        raise Exception()
                    model = MultinomialNB()
                else:
                    model = BernoulliNB()

            else:

                if not np.issubdtype(y.dtype, np.number):
                    results["error"] = "Target must be numeric for regression."
                    raise Exception()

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

        except:
            return render_template("index.html",
                                   columns=session["columns"],
                                   results=results)

    columns = session.get("columns")

    return render_template("index.html",
                           columns=columns,
                           results=results)


if __name__ == "__main__":
    app.run()