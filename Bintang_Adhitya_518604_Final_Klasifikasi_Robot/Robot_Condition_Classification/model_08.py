"""Regenerasi submission Model 08. Sumber: model_08_fix.ipynb."""

from pathlib import Path
from xgboost import XGBClassifier
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from zipfile import ZipFile
import pandas as pd
import numpy as np
import torch
from tabm import TabM
from rtdl_num_embeddings import LinearReLUEmbeddings
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

def load_data():
    path = Path("robot-condition-classification-challenge.zip")
    if not path.is_file():
        path = Path("upload") / path
    tables = []
    with ZipFile(path) as archive:
        for filename in ("train.csv", "test.csv", "sample_submission.csv"):
            with archive.open(filename) as source:
                tables.append(pd.read_csv(source))
    return tables

def tabm_probabilities(features, labels, test, classes):
    # Mulai dari bobot acak. Seed dan jumlah epoch mengikuti uji lokal.
    categorical = ["terrain", "robot_type"]
    numeric = features.columns.difference(categorical)
    torch.manual_seed(42)
    numerical = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
    )
    preprocess = ColumnTransformer([
        ("numeric", numerical, numeric),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])
    train_input = torch.tensor(preprocess.fit_transform(features), dtype=torch.float32)
    test_input = torch.tensor(preprocess.transform(test), dtype=torch.float32)
    targets = torch.tensor(labels)
    weights = torch.tensor(compute_sample_weight("balanced", labels) ** .5, dtype=torch.float32)
    width = train_input.shape[1]
    model = TabM.make(
        n_num_features=width, num_embeddings=LinearReLUEmbeddings(width),
        d_out=len(classes), n_blocks=2, d_block=128, k=8, dropout=.15,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    for _ in range(40):
        for batch in torch.randperm(len(train_input)).split(256):
            optimizer.zero_grad()
            logits = model(train_input[batch])
            batch_targets = targets[batch, None].expand(-1, model.k)
            loss = torch.nn.functional.cross_entropy(
                logits.transpose(1, 2), batch_targets, reduction="none",
            )
            (loss.mean(dim=1) * weights[batch]).mean().backward()
            optimizer.step()

    # Gabungkan peluang dari semua kepala untuk tiap baris.
    model.eval()
    with torch.no_grad():
        pred = torch.cat([
            model(batch).softmax(-1).mean(1)
            for batch in test_input.split(256)
        ]).numpy()
    return pred

def add_residuals(a, y, b):
    # Perkirakan pembacaan normal pada beban, kecepatan, dan jenis robot yang sama.
    groups=['terrain','robot_type']
    context=['commanded_speed_mps','payload_kg','ambient_temp_c']
    prep=ColumnTransformer([('numeric',make_pipeline(SimpleImputer(),StandardScaler()),context),
                            ('category',OneHotEncoder(handle_unknown='ignore'),groups)])
    left,right=a.copy(),b.copy()
    columns = [
        'motor_current_a','motor_temp_c','vibration_rms','wheel_slip_ratio',
        'odom_residual_m','imu_yaw_std','lidar_quality','battery_voltage_v','encoder_disagreement']
    for col in columns:
        normal=y.eq('normal') & a[col].notna()
        model=make_pipeline(prep,Ridge(alpha=10))
        model.fit(a.loc[normal],a.loc[normal,col])
        for x in (left,right):
            x[col+'_residual']=x[col]-model.predict(x)
    return left,right

def xgboost_probabilities(features, labels, test):
    def add_temperature(frame):
        return frame.assign(delta_temp=frame.motor_temp_c - frame.ambient_temp_c)

    train, valid = add_residuals(add_temperature(features), labels, add_temperature(test))
    train = pd.get_dummies(train, columns=["terrain", "robot_type"])
    valid = pd.get_dummies(valid, columns=["terrain", "robot_type"])
    valid = valid.reindex(columns=train.columns, fill_value=False)

    classes, encoded = np.unique(labels, return_inverse=True)
    weights = compute_sample_weight("balanced", labels) ** .5
    model = XGBClassifier(
        n_estimators=450, max_depth=3, learning_rate=.04, reg_lambda=5,
        subsample=.85, colsample_bytree=.85, n_jobs=2, random_state=42, tree_method="hist",
    )
    with threadpool_limits(limits=2):
        model.fit(train, encoded, sample_weight=weights / weights.mean())
        return classes, model.predict_proba(valid)

def save_submission(test, template, predicted, filename):
    submission = pd.DataFrame({"Id": test["Id"], "fault_type": predicted})
    if (list(submission) != list(template) or not submission["Id"].is_unique
            or not submission["Id"].equals(template["Id"])
            or not submission["fault_type"].isin(
                ["normal", "motor_fault", "wheel_slip", "sensor_fault"]).all()):
        raise ValueError("Periksa ID, label, dan format CSV.")
    submission.to_csv(filename, index=False)
    print(filename, len(submission), submission["fault_type"].value_counts().to_dict())


if __name__ == "__main__":
    torch.set_num_threads(2)
    train, test, template = load_data()
    features = train.drop(columns=["Id", "fault_type"])
    labels = train["fault_type"]
    test_features = test[features.columns]
    classes, encoded = np.unique(labels, return_inverse=True)
    print("Baris latihan:", len(train))
    print("Baris test:", len(test))
    print("Jumlah fitur:", features.shape[1])
    print("Urutan kelas:", list(classes))
    print(labels.value_counts().to_string())

    tabm = tabm_probabilities(features, encoded, test_features, classes)
    boost_classes, boost = xgboost_probabilities(features, labels, test_features)
    np.testing.assert_array_equal(classes, boost_classes)
    predicted = classes[((tabm + boost) / 2).argmax(axis=1)]
    print("Ukuran tabel peluang TabM:", tabm.shape)
    print("Ukuran tabel peluang XGBoost:", boost.shape)

    save_submission(test, template, predicted, "submission_model_08.csv")
    print(pd.read_csv("submission_model_08.csv").head().to_string(index=False))
