from flask import Flask, render_template, request
import pandas as pd
from performance_model import process_student

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    df = pd.read_csv("students.csv")
    df["name"] = df["name"].astype(str).str.strip()
    names = df["name"].tolist()

    result = None

    if request.method == "POST":
        selected_name = request.form.get("name")
        result, _, _ = process_student(selected_name)

    return render_template("index.html", names=names, result=result)


@app.route("/clustering")
def clustering():
    # No student selection needed
    _, male_80, female_80 = process_student(None)

    return render_template(
        "clustering.html",
        male_80=male_80,
        female_80=female_80
    )


if __name__ == "__main__":
    app.run(debug=True)