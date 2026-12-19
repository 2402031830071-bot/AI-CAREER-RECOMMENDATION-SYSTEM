"""Generate a synthetic career-recommendation dataset (career_dataset.csv).

Each career has a "profile": the typical skill levels (1-10) of people who
succeed in it. We sample students around those profiles and add noise, so the
ML model has realistic, overlapping classes to learn from.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

SKILLS = ["Math", "Programming", "Biology", "Creativity",
          "Communication", "Leadership", "Problem_Solving"]

# Typical skill means per career, in the order of SKILLS
PROFILES = {
    "Data Scientist":        [9, 8, 3, 4, 5, 4, 9],
    "Software Developer":    [7, 9, 2, 5, 4, 4, 8],
    "Doctor":                [6, 2, 9, 3, 8, 6, 8],
    "Business Manager":      [5, 3, 2, 4, 8, 9, 7],
    "Graphic Designer":      [3, 4, 2, 9, 6, 4, 5],
    "Teacher":               [5, 3, 4, 6, 9, 6, 6],
    "Research Scientist":    [8, 5, 8, 5, 5, 4, 9],
    "Marketing Specialist":  [4, 3, 2, 8, 9, 7, 6],
}

INTERESTS = {
    "Data Scientist":       {"Technology": 0.6, "Science": 0.2, "Business": 0.2},
    "Software Developer":   {"Technology": 0.85, "Arts": 0.05, "Science": 0.1},
    "Doctor":               {"Healthcare": 0.85, "Science": 0.15},
    "Business Manager":     {"Business": 0.85, "Technology": 0.1, "Education": 0.05},
    "Graphic Designer":     {"Arts": 0.85, "Technology": 0.1, "Business": 0.05},
    "Teacher":              {"Education": 0.8, "Arts": 0.1, "Science": 0.1},
    "Research Scientist":   {"Science": 0.8, "Healthcare": 0.1, "Technology": 0.1},
    "Marketing Specialist": {"Business": 0.6, "Arts": 0.3, "Technology": 0.1},
}

EDUCATION = {
    "Data Scientist":       {"Bachelors": 0.4, "Masters": 0.5, "PhD": 0.1},
    "Software Developer":   {"Bachelors": 0.7, "Masters": 0.25, "PhD": 0.05},
    "Doctor":               {"Bachelors": 0.3, "Masters": 0.4, "PhD": 0.3},
    "Business Manager":     {"Bachelors": 0.5, "Masters": 0.45, "PhD": 0.05},
    "Graphic Designer":     {"Bachelors": 0.8, "Masters": 0.15, "PhD": 0.05},
    "Teacher":              {"Bachelors": 0.6, "Masters": 0.35, "PhD": 0.05},
    "Research Scientist":   {"Bachelors": 0.1, "Masters": 0.35, "PhD": 0.55},
    "Marketing Specialist": {"Bachelors": 0.7, "Masters": 0.28, "PhD": 0.02},
}

WORK_STYLE = {
    "Data Scientist":       {"Solo": 0.3, "Team": 0.4, "Mixed": 0.3},
    "Software Developer":   {"Solo": 0.4, "Team": 0.3, "Mixed": 0.3},
    "Doctor":               {"Solo": 0.1, "Team": 0.6, "Mixed": 0.3},
    "Business Manager":     {"Solo": 0.05, "Team": 0.75, "Mixed": 0.2},
    "Graphic Designer":     {"Solo": 0.5, "Team": 0.2, "Mixed": 0.3},
    "Teacher":              {"Solo": 0.2, "Team": 0.4, "Mixed": 0.4},
    "Research Scientist":   {"Solo": 0.5, "Team": 0.2, "Mixed": 0.3},
    "Marketing Specialist": {"Solo": 0.1, "Team": 0.6, "Mixed": 0.3},
}


def pick(prob_dict):
    return rng.choice(list(prob_dict), p=list(prob_dict.values()))


def main(n_per_career=200):
    rows = []
    for career, means in PROFILES.items():
        for _ in range(n_per_career):
            skills = np.clip(np.round(rng.normal(means, 1.5)), 1, 10).astype(int)
            row = dict(zip(SKILLS, skills))
            row["Interest_Area"] = pick(INTERESTS[career])
            row["Education"] = pick(EDUCATION[career])
            row["Work_Style"] = pick(WORK_STYLE[career])
            row["Career"] = career
            rows.append(row)
    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv("career_dataset.csv", index=False)
    print(f"Saved career_dataset.csv with {len(df)} rows")
    print(df["Career"].value_counts())


if __name__ == "__main__":
    main()
