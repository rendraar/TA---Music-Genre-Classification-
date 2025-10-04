import os
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, GlobalAveragePooling2D, Input

# ==== Config ====
IMAGE_SIZE = (224, 224)
DATASET_PATH = 'Data/images_original'  # pastikan ini benar
genres = os.listdir(DATASET_PATH)

# ==== Load & preprocess images ====
def load_images(use_resnet=False):
    X, y = [], []
    for label, genre in enumerate(genres):
        genre_path = os.path.join(DATASET_PATH, genre)
        for img_file in tqdm(os.listdir(genre_path), desc=f'Loading {genre}'):
            img_path = os.path.join(genre_path, img_file)
            img = load_img(img_path, target_size=IMAGE_SIZE)
            img_array = img_to_array(img)
            if use_resnet:
                img_array = preprocess_input(img_array)
            else:
                img_array = img_array / 255.0
            X.append(img_array)
            y.append(label)
    X = np.array(X)
    y = np.array(y)
    return X, y

# ==== CNN Feature Extractor ====
def build_cnn_model():
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Conv2D(256, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        GlobalAveragePooling2D(),  # hasil mendekati 1024-dimensi
    ])
    return model

# ==== Extract features using CNN ====
def extract_features_with_cnn(X):
    cnn_model = build_cnn_model()
    features = cnn_model.predict(X, verbose=1)
    return features

# ==== Extract features using ResNet ====
def extract_features_with_resnet(X):
    base_model = ResNet50(weights='imagenet', include_top=False, pooling='avg', input_shape=(224, 224, 3))
    features = base_model.predict(X, verbose=1)
    return features

# ==== Train and evaluate ====
def train_and_evaluate(X_feat, y, model_type='xgb'):
    X_train, X_test, y_train, y_test = train_test_split(X_feat, y, test_size=0.2, random_state=42)
    if model_type == 'xgb':
        model = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss')
    else:
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"\n=== {model_type.upper()} Report ===")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, target_names=genres))

# ==== Main ====
if __name__ == "__main__":
    # CNN Path
    print("\n[1] Loading images for CNN...")
    X_cnn, y_cnn = load_images(use_resnet=False)
    X_cnn_feat = extract_features_with_cnn(X_cnn)
    train_and_evaluate(X_cnn_feat, y_cnn, model_type='xgb')
    train_and_evaluate(X_cnn_feat, y_cnn, model_type='rf')

    # ResNet Path
    print("\n[2] Loading images for ResNet...")
    X_resnet, y_resnet = load_images(use_resnet=True)
    X_resnet_feat = extract_features_with_resnet(X_resnet)
    train_and_evaluate(X_resnet_feat, y_resnet, model_type='xgb')
    train_and_evaluate(X_resnet_feat, y_resnet, model_type='rf')
