# 导入包
# 云端部署：选择Python 3.12，并将随附requirements.txt提交至应用目录。
# 新模型：糖尿病前期及糖尿病各8个特征；按各自模型保存的顺序输入。
# 输入完整的原始数值：对应标准化器只转换一次，再由5个RF分别预测并平均概率。
import logging
import sys
from importlib.metadata import PackageNotFoundError, version

import streamlit as st

st.set_page_config(page_title="MCI Identification Tool", layout="wide")


def ensure_compatible_environment():
    """在反序列化之前检查已验证的环境，避免旧模型被新版sklearn错误读取。"""
    expected_versions = {"scikit-learn": "1.6.1", "imbalanced-learn": "0.13.0"}
    current_versions = {}
    for package in expected_versions:
        try:
            current_versions[package] = version(package)
        except PackageNotFoundError:
            current_versions[package] = "not installed"
    current_python = sys.version_info[:2]
    if current_python != (3, 12) or current_versions != expected_versions:
        st.error("The deployment environment does not match the saved models.")
        details = [
            "Expected Python: 3.12",
            f"Current Python: {current_python[0]}.{current_python[1]}",
        ]
        for package, expected in expected_versions.items():
            details.append(f"{package}: expected {expected}; current {current_versions[package]}")
        st.code("\n".join(details), language="text")
        st.info(
            "Redeploy this app using Python 3.12 in Advanced settings and the supplied "
            "requirements.txt. Changing prediction.py alone does not change the Cloud Python version."
        )
        st.stop()


ensure_compatible_environment()

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier


## ===================== 加载模型 =====================##
# 糖尿病标准化器、模型
#model_diabetes = joblib.load("C:/Users/HZH/Desktop/MCI再修改/模型部署/rf_model_diabetes.pkl")
#model_diabetes_standardizer = joblib.load("C:/Users/HZH/Desktop/MCI再修改/模型部署/standardizer_diabetes.pkl")
# 糖尿病前期标准化器、模型
#model_prediabetes = joblib.load("C:/Users/HZH/Desktop/MCI再修改/模型部署/rf_model_prediabetes.pkl")
#model_prediabetes_standardizer = joblib.load("C:/Users/HZH/Desktop/MCI再修改/模型部署/standardizer_prediabetes.pkl")


@st.cache_resource(show_spinner=False)
def load_model_files():
    # 保留本次上传代码的4个相对路径；缓存后页面交互不重复反序列化。
    model_diabetes = joblib.load("rf_model_diabetes.pkl")
    model_diabetes_standardizer = joblib.load("standardizer_diabetes.pkl")
    model_prediabetes = joblib.load("rf_model_prediabetes.pkl")
    model_prediabetes_standardizer = joblib.load("standardizer_prediabetes.pkl")
    return (model_diabetes, model_diabetes_standardizer,
            model_prediabetes, model_prediabetes_standardizer)


try:
    (model_diabetes, model_diabetes_standardizer,
     model_prediabetes, model_prediabetes_standardizer) = load_model_files()
except Exception:
    logging.getLogger(__name__).exception("Loading the saved model files failed.")
    st.error("The saved models or standardizers could not be loaded.")
    st.info(
        "Place all four .pkl files in the app directory and install the supplied requirements.txt. "
        "See Manage app logs for the full loading error."
    )
    st.stop()

#streamlit run "C:/Users/HZH/Desktop/MCI再修改/模型部署/prediction.py"


## ===================== 开头设置 =====================##
MODEL_FORMAT = "mi5_train1_scaler_params_threshold_v1"
N_MODELS = 5
MODEL_CONFIG = {
    "Prediabetes": {
        "bundle": model_prediabetes,
        "standardizer": model_prediabetes_standardizer,
        "features": [
            "Education", "Residence", "IADL", "Depression", "Loneliness",
            "Handgrip_strength", "Weight", "mDMT"
        ],
    },
    "Diabetes": {
        "bundle": model_diabetes,
        "standardizer": model_diabetes_standardizer,
        "features": [
            "Gender", "Education", "IADL", "Depression",
            "Height", "Weight", "mDMT", "Handgrip_strength"
        ],
    },
}

EDUCATION_LABELS = {
    1: "Illiterate",
    2: "Less than Middle school",
    3: "Middle school and above",
}
GENDER_LABELS = {0: "Female", 1: "Male"}
RESIDENCE_LABELS = {0: "Rural", 1: "Urban"}
YES_NO_LABELS = {0: "No", 1: "Yes"}
CATEGORY_LABELS = {
    "Education": EDUCATION_LABELS,
    "Gender": GENDER_LABELS,
    "Residence": RESIDENCE_LABELS,
    "IADL": YES_NO_LABELS,
    "Depression": YES_NO_LABELS,
    "Loneliness": YES_NO_LABELS,
}
CATEGORICAL_FEATURES = set(CATEGORY_LABELS)
FEATURE_NAMES = {
    "Education": "Education",
    "Gender": "Gender",
    "Residence": "Residence",
    "mDMT": "Annual mean daily mean temperature (°C)",
    "IADL": "IADL impairment",
    "Depression": "Depression",
    "Loneliness": "Loneliness",
    "Handgrip_strength": "Handgrip strength (kg)",
    "Height": "Height (m)",
    "Weight": "Weight (kg)",
}
SHAP_FEATURE_NAMES = {**FEATURE_NAMES, "mDMT": "mDMT (°C)"}
NUMERICAL_INPUTS = {
    # min、max为输入校验范围，不代表模型已在整个范围内得到验证。
    "mDMT": {"min_value": -30.0, "max_value": 50.0, "value": 15.0, "step": 0.1, "format": "%.1f"},
    "Handgrip_strength": {"min_value": 0.0, "max_value": 120.0, "value": 30.0, "step": 0.1, "format": "%.1f"},
    "Height": {"min_value": 0.8, "max_value": 2.5, "value": 1.60, "step": 0.01, "format": "%.2f"},
    "Weight": {"min_value": 10.0, "max_value": 250.0, "value": 60.0, "step": 0.1, "format": "%.1f"},
}
FEATURE_HELP = {
    "Residence": "Usual place of residence: rural or urban.",
    "mDMT": (
        "Annual mean daily mean temperature for the participant's residential area "
        "and assessment year (°C), using the data source and matching method used in the study."
    ),
    "IADL": (
        "Yes: difficulty in at least one of managing money, taking medication, shopping, "
        "preparing meals, housework, or using a telephone."
    ),
    "Handgrip_strength": "Measured handgrip strength in kilograms.",
    "Height": "Measured height in meters; for example, enter 1.60 for 160 cm.",
    "Weight": "Measured body weight in kilograms.",
}


## ===================== 核对模型与共同标准化器 =====================##
def check_model(bundle, standardizer, expected_features):
    """读取5模型打包字典，核对原始列、转换后的列、类别及配套标准器。"""
    if not isinstance(bundle, dict) or bundle.get("format") != MODEL_FORMAT:
        raise ValueError("The selected file is not the expected five-model RF bundle.")
    features = list(bundle.get("feature_names", []))
    if features != list(expected_features):
        raise ValueError(f"Unexpected input features or order: {features}.")
    if bundle.get("input_scale") != "raw":
        raise ValueError("The saved bundle does not specify raw input values.")
    models = bundle.get("models", [])
    if len(models) != N_MODELS:
        raise ValueError("The RF bundle must contain five fitted models.")
    threshold = float(bundle.get("threshold", np.nan))
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("The saved classification threshold is missing or invalid.")

    bundled_standardizer = bundle.get("standardizer")
    for scaler in [standardizer, bundled_standardizer]:
        if not hasattr(scaler, "feature_names_in_"):
            raise ValueError("A fitted standardizer with saved feature names is required.")
        if list(scaler.feature_names_in_) != features:
            raise ValueError("The model and standardizer have different input features.")
    scaled_features = list(standardizer.get_feature_names_out())
    if list(bundled_standardizer.get_feature_names_out()) != scaled_features:
        raise ValueError("The separate and bundled standardizers have different output features.")
    if len(scaled_features) != len(features) or set(scaled_features) != set(features):
        raise ValueError("The saved standardizer changes the input feature set unexpectedly.")
    # 比较冻结的连续变量参数，不拟合或转换任何样本。
    for name in ["continuous", "categorical"]:
        column_lists = []
        for scaler in [standardizer, bundled_standardizer]:
            matches = [cols for key, _, cols in scaler.transformers_ if key == name]
            if len(matches) != 1:
                raise ValueError(f"The standardizer is missing its {name} columns.")
            column_lists.append(list(matches[0]))
        if column_lists[0] != column_lists[1]:
            raise ValueError("The separate and bundled standardizers use different columns.")
    for attribute in ["mean_", "scale_"]:
        separate = getattr(standardizer.named_transformers_["continuous"], attribute)
        bundled = getattr(bundled_standardizer.named_transformers_["continuous"], attribute)
        if not np.allclose(separate, bundled, rtol=0, atol=1e-12):
            raise ValueError("The separate standardizer does not match the RF bundle.")

    estimators, class_indices = [], []
    for index, model in enumerate(models, 1):
        steps = getattr(model, "named_steps", {})
        if list(steps) != ["scale", "model"] or steps["scale"] != "passthrough":
            raise ValueError(f"RF model {index} does not use the expected shared-standardizer format.")
        estimator = steps["model"]
        if not isinstance(estimator, RandomForestClassifier):
            raise ValueError(f"Saved model {index} is not a random forest classifier.")
        if list(estimator.feature_names_in_) != scaled_features:
            raise ValueError(f"RF model {index} expects different standardized columns.")
        classes = np.asarray(estimator.classes_)
        if classes.shape != (2,) or set(classes.tolist()) != {0, 1}:
            raise ValueError("Saved models must use class 0 for non-MCI and class 1 for MCI.")
        estimators.append(estimator)
        class_indices.append(int(np.flatnonzero(classes == 1)[0]))
    return {
        "models": models, "estimators": estimators, "features": features,
        "standardizer": standardizer, "scaled_features": scaled_features,
        "class_indices": class_indices, "threshold": threshold,
    }


def make_input_frame(input_data, features):
    """建立原始尺度的单人数据，保持模型保存的列顺序和训练编码。"""
    missing = [feature for feature in features if feature not in input_data]
    if missing:
        raise ValueError(f"Please provide values for: {', '.join(missing)}.")
    frame = pd.DataFrame([input_data], columns=features).apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Please provide a finite value for every feature.")
    for feature in features:
        if feature in CATEGORY_LABELS and frame.iloc[0][feature] not in CATEGORY_LABELS[feature]:
            raise ValueError(f"Invalid category for {FEATURE_NAMES[feature]}.")
    return frame


## ===================== 单人预测：标准化一次、5个概率取平均 =====================##
def predict_probability(context, raw_frame):
    if list(raw_frame.columns) != context["features"] or len(raw_frame) != 1:
        raise ValueError("Prediction requires one complete record in the saved feature order.")
    scaled_frame = context["standardizer"].transform(raw_frame)
    if not isinstance(scaled_frame, pd.DataFrame):
        scaled_frame = pd.DataFrame(scaled_frame, columns=context["scaled_features"], index=raw_frame.index)
    if list(scaled_frame.columns) != context["scaled_features"]:
        raise ValueError("The standardizer returned an unexpected feature order.")
    if not np.isfinite(scaled_frame.to_numpy(dtype=float)).all():
        raise ValueError("The standardized input contains invalid values.")

    individual_probabilities = []
    for model, class_index in zip(context["models"], context["class_indices"]):
        probabilities = np.asarray(model.predict_proba(scaled_frame), dtype=float)
        if (probabilities.shape != (1, 2) or not np.isfinite(probabilities).all()
                or np.any(probabilities < 0) or np.any(probabilities > 1)
                or not np.isclose(probabilities[0].sum(), 1.0)):
            raise ValueError("A saved model returned invalid probabilities.")
        individual_probabilities.append(float(probabilities[0, class_index]))
    probability = float(np.mean(individual_probabilities))
    return {
        "probability": probability,
        "individual_probabilities": np.asarray(individual_probabilities),
        "threshold": context["threshold"],
        "above_cutoff": probability >= context["threshold"],
        "scaled_frame": scaled_frame,
    }


## ===================== SHAP解释：解释5个RF的平均概率 =====================##
def get_shap_values(context, raw_frame, scaled_frame, expected_probability):
    # RF使用标准化列；展示时将贡献重新排列到原始变量顺序。
    original_order = [list(scaled_frame.columns).index(feature) for feature in raw_frame.columns]
    shap_values, base_values = [], []
    for estimator, class_index in zip(context["estimators"], context["class_indices"]):
        explainer = shap.TreeExplainer(estimator, feature_perturbation="tree_path_dependent")
        raw_values = explainer.shap_values(scaled_frame)
        if isinstance(raw_values, list):
            values = np.asarray(raw_values[class_index], dtype=float)[0]
        else:
            raw_values = np.asarray(raw_values, dtype=float)
            if raw_values.shape != (1, scaled_frame.shape[1], 2):
                raise ValueError(f"Unexpected SHAP array shape: {raw_values.shape}.")
            values = raw_values[0, :, class_index]
        if values.shape != (scaled_frame.shape[1],):
            raise ValueError("The SHAP feature count does not match the input.")
        shap_values.append(values[original_order])
        base_values.append(float(np.asarray(explainer.expected_value).reshape(-1)[class_index]))
    values = np.mean(shap_values, axis=0)
    base_value = float(np.mean(base_values))
    if not np.isfinite(values).all() or not np.isfinite(base_value):
        raise ValueError("The SHAP explanation contains invalid values.")
    if not np.isclose(base_value + values.sum(), expected_probability, atol=1e-6, rtol=1e-6):
        raise ValueError("The SHAP explanation does not match the displayed mean MCI probability.")
    return base_value, values


def get_display_values(raw_frame):
    """图中显示原始单位和类别标签，不把Z-score当成原始测量值。"""
    display_values = []
    for feature in raw_frame.columns:
        value = raw_frame.iloc[0][feature]
        if feature in CATEGORY_LABELS:
            display_values.append(CATEGORY_LABELS[feature][int(value)])
        else:
            display_values.append(f"{value:.2f}" if feature == "Height" else f"{value:.1f}")
    return np.asarray(display_values, dtype=object)


def show_shap_explanation(context, raw_frame, result):
    base_value, values = get_shap_values(
        context, raw_frame, result["scaled_frame"], result["probability"]
    )
    display_names = [SHAP_FEATURE_NAMES[feature] for feature in raw_frame.columns]
    st.subheader("📊 Force Plot")
    st.caption("Red increases and blue decreases the model's MCI probability relative to its baseline.")
    force_plot = shap.force_plot(
        base_value, values,
        features=get_display_values(raw_frame), feature_names=display_names,
        out_names="MCI probability", matplotlib=False, contribution_threshold=0,
    )
    force_html = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        + shap.getjs()
        + "</head><body style='margin:0'>"
        + force_plot.html()
        + "</body></html>"
    )
    if callable(getattr(st, "iframe", None)):
        st.iframe(force_html, height=300, alt="Individual SHAP force plot for MCI probability")
    else:
        import streamlit.components.v1 as components
        components.html(force_html, height=300, scrolling=True)


## ===================== 页面及单样本预测 =====================##
def main():
    st.sidebar.title("👉 Model Selection")
    population_labels = {"Prediabetes": "🟡 Prediabetes", "Diabetes": "🔴 Diabetes"}
    model_option = st.sidebar.selectbox(
        "Population", ["Prediabetes", "Diabetes"],
        format_func=population_labels.get, label_visibility="collapsed",
    )
    config = MODEL_CONFIG[model_option]
    st.title(f"MCI screening in adults with {model_option.lower()}")
    try:
        context = check_model(config["bundle"], config["standardizer"], config["features"])
    except Exception as error:
        st.error(f"Model validation failed: {error}")
        st.stop()

    input_data = {}
    with st.form("prediction_form"):
        columns = st.columns(2)
        for index, feature in enumerate(context["features"]):
            with columns[index % 2]:
                label = FEATURE_NAMES[feature]
                key = f"{model_option}_{feature}"
                help_text = FEATURE_HELP.get(feature)
                if feature in CATEGORICAL_FEATURES:
                    labels = CATEGORY_LABELS[feature]
                    input_data[feature] = st.selectbox(
                        label, options=list(labels),
                        format_func=lambda value, labels=labels: labels[value],
                        key=key, help=help_text,
                    )
                else:
                    input_data[feature] = st.number_input(
                        label, key=key, help=help_text, **NUMERICAL_INPUTS[feature]
                    )
        submitted = st.form_submit_button("Calculate MCI probability", type="primary")

    if submitted:
        try:
            raw_frame = make_input_frame(input_data, context["features"])
            result = predict_probability(context, raw_frame)
            st.metric("MCI probability", f"{result['probability']:.1%}")
        except Exception as error:
            st.error(f"Prediction failed: {error}")
            return
        try:
            show_shap_explanation(context, raw_frame, result)
        except Exception as error:
            st.error(f"SHAP explanation failed: {error}")


if __name__ == "__main__":
    main()
