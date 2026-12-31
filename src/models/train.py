from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


RANDOM_SEED = 42


def build_estimators():
    return {
        "SVM": Pipeline([
            ("scale", StandardScaler()),
            ("classifier", SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42)),
        ]),
        "KNN": Pipeline([
            ("scale", StandardScaler()),
            ("classifier", KNeighborsClassifier(n_neighbors=5, weights="distance")),
        ]),
        "Decision Tree": DecisionTreeClassifier(
            criterion="gini", max_depth=None, random_state=42, class_weight="balanced"
        ),
        "Gaussian NB": Pipeline([
            ("scale", StandardScaler()),
            ("classifier", GaussianNB()),
        ]),
    }


def build_model_searches():
    return {
        "SVM": (
            Pipeline([
                ("scale", StandardScaler()),
                ("classifier", SVC(kernel="rbf", random_state=RANDOM_SEED)),
            ]),
            {
                "classifier__C": [0.1, 1.0, 10.0],
                "classifier__gamma": ["scale", 0.01],
            },
        ),
        "KNN": (
            Pipeline([
                ("scale", StandardScaler()),
                ("classifier", KNeighborsClassifier()),
            ]),
            {
                "classifier__n_neighbors": [3, 5, 7],
                "classifier__weights": ["uniform", "distance"],
                "classifier__p": [2],
            },
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RANDOM_SEED, class_weight="balanced"),
            {
                "max_depth": [None, 8],
                "min_samples_split": [2, 5],
                "criterion": ["gini"],
            },
        ),
        "Gaussian NB-original": (
            GaussianNB(),
            {"var_smoothing": [1e-9, 1e-8, 1e-7]},
        ),
        "Gaussian NB-scaled": (
            Pipeline([
                ("scale", StandardScaler()),
                ("classifier", GaussianNB()),
            ]),
            {"classifier__var_smoothing": [1e-9, 1e-8, 1e-7]},
        ),
    }
