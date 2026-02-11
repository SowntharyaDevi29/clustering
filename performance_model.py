import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import os, imageio

def process_student(name):
    df = pd.read_csv("students.csv")
    df["name"] = df["name"].astype(str).str.strip()

    # ---------- AVG ----------
    df["avg"] = df[["sem1","sem2","sem3","sem4","sem5"]].mean(axis=1)

    # ---------- CLUSTERING ----------
    scaler = StandardScaler()
    X = scaler.fit_transform(df[["avg"]])
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(X)

    means = df.groupby("cluster")["avg"].mean()
    high = means.idxmax()
    low = means.idxmin()

    df["cluster_label"] = df["cluster"].apply(
        lambda x: "High Performer" if x==high else "Low Performer" if x==low else "Average Performer"
    )

    # ---------- 80% ABOVE LIST ----------
    high_df = df[df["avg"] >= 400]

    male_80 = high_df[high_df["gender"]=="Male"]["name"].tolist()
    female_80 = high_df[high_df["gender"]=="Female"]["name"].tolist()

    # ---------- PREDICTION ----------
    result = None
    if name:
        name = name.strip()
        if name in df["name"].values:
            s = df[df["name"]==name].iloc[0]

            sem = np.array([1,2,3,4,5]).reshape(-1,1)
            marks = np.array([s.sem1,s.sem2,s.sem3,s.sem4,s.sem5])

            model = LinearRegression()
            model.fit(sem, marks)
            pred6 = model.predict([[6]])[0]

            # graph animation
            os.makedirs("static", exist_ok=True)
            frames=[]
            for i in range(1,6):
                plt.figure()
                plt.plot(range(1,i+1), marks[:i], marker="o")
                plt.ylim(0,500)
                plt.xlabel("Semester")
                plt.ylabel("Marks")
                plt.title(name)
                fname=f"static/f{i}.png"
                plt.savefig(fname)
                plt.close()
                frames.append(imageio.imread(fname))
            imageio.mimsave("static/graph.gif",frames,duration=0.6)

            if pred6 >= 400: grade="Excellent"
            elif pred6 >= 300: grade="Good"
            elif pred6 >= 200: grade="Average"
            elif pred6 >= 100: grade="Poor"
            else: grade="Fail"

            result = (round(pred6,2), grade)

    return result, male_80, female_80