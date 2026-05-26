import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ---------------- TITLE ----------------
st.title("Decision Tree Regressor")

# ---------------- FILE UPLOAD ----------------
uploaded_file = st.file_uploader("Upload CSV File for Prediction", type=["csv"])

if uploaded_file is not None:

    # ---------------- LOAD DATA ----------------
    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Dataset Shape")
    st.write("Rows:", df.shape[0], "Columns:", df.shape[1])

    # ---------------- MISSING VALUES ----------------
    st.subheader("Missing Values")
    st.write(df.isnull().sum())

    # Drop missing values
    df = df.dropna()

    # Keep only numeric columns
    numeric_df = df.select_dtypes(include=np.number)

    if numeric_df.shape[1] < 2:
        st.warning(
            "The uploaded dataset needs at least 2 numeric columns: "
            "one target and one or more feature columns."
        )

    else:

        # ---------------- TARGET COLUMN ----------------
        st.subheader("Numeric Columns")
        st.write(numeric_df.columns.tolist())

        target_column = st.selectbox("Choose the Target Column", numeric_df.columns)

        X = numeric_df.drop(columns=[target_column])
        y = numeric_df[target_column]

        if X.shape[1] == 0:
            st.warning(
                "Please choose a numeric target column "
                "that leaves at least one feature column."
            )

        else:

            st.subheader("Feature Columns")
            st.write(X.columns.tolist())

            # ---------------- TEST SIZE ----------------
            test_size = st.slider(
                "Select Test Size",
                min_value=0.1,
                max_value=0.5,
                value=0.2,
                step=0.05,
            )

            # ---------------- TRAIN TEST SPLIT ----------------
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )

            # ---------------- MODEL ----------------
            dtr = DecisionTreeRegressor(random_state=42)

            # ---------------- GRID SEARCH ----------------
            param_grid = {
                "criterion": [
                    "squared_error",
                    "friedman_mse",
                    "absolute_error",
                    "poisson",
                ],
                "splitter": ["best", "random"],
                "max_depth": [None, 10, 20, 30],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            }

            grid_search = GridSearchCV(
                estimator=dtr, param_grid=param_grid, cv=5, n_jobs=-1, scoring="r2"
            )

            # ---------------- TRAIN MODEL ----------------
            grid_search.fit(X_train, y_train)

            best_params = grid_search.best_params_
            best_model = grid_search.best_estimator_

            # ---------------- PREDICTIONS ----------------
            y_pred = best_model.predict(X_test)

            # ---------------- METRICS ----------------
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)

            # ---------------- RESULTS ----------------
            st.subheader("Grid Search Results")
            st.write("Best Parameters:", best_params)

            st.subheader("Model Performance")
            st.write("Mean Squared Error:", mse)
            st.write("R² Score:", r2)

            st.subheader("Prediction Sample")
            st.write(y_pred[:5])
