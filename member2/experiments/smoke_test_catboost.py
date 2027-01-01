import numpy as np

from catboost import CatBoostRegressor
from lifelines.utils import concordance_index

rng = np.random.default_rng(42)

X = rng.normal(size=(200, 4))

t = np.exp(
    5 - 1.5 * X[:, 0]
    + rng.normal(0, 0.15, 200)
)

event = np.ones(200, dtype=int)
event[::5] = 0

labels = np.column_stack([
    t,
    np.where(event == 1, t, -1.0)
])

X[::10, 2] = np.nan

for dist in ["Normal", "Logistic", "Extreme"]:

    model = CatBoostRegressor(
        iterations=100,
        depth=3,
        learning_rate=0.05,
        loss_function=f"SurvivalAft:dist={dist};scale=1.0",
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=4,
        use_best_model=False
    )

    model.fit(X[:150], labels[:150])

    risk = -model.predict(
        X[150:],
        prediction_type="RawFormulaVal"
    )

    assert np.isfinite(risk).all()

    c = concordance_index(
        t[150:],
        -risk,
        event[150:]
    )

    print(dist, "C-index:", round(c, 6))

    assert c > 0.65, "Check risk direction or survival API"

print("ALL CATBOOST SMOKE TESTS PASSED")
