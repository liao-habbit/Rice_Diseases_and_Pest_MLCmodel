from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
import os
import pandas as pd 
import shutil

# merge_df and shuffle all image.
df1 = pd.read_csv(rf'dataset\train.csv')
df2 = pd.read_csv(rf'dataset\valid.csv')
df3 = pd.read_csv(rf'dataset\test.csv')
df = pd.concat([df1, df2, df3], axis=0, ignore_index=True)
label_cols = [str(i) for i in list(range(1, 14))]

# Multi-label targets
X = df.drop(columns=label_cols)
y = df[label_cols].values

# First split: 70% / 30%
splitter1 = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.3,random_state=42)
train_idx, temp_idx = next(splitter1.split(X, y))
train_df = df.iloc[train_idx].copy()
temp_df = df.iloc[temp_idx].copy()

# Second split: 20% / 10%
splitter2 = MultilabelStratifiedShuffleSplit(n_splits=1,test_size=1/3,random_state=42)
valid_idx, test_idx = next(splitter2.split( temp_df.drop(columns=label_cols),temp_df[label_cols].values))
valid_df = temp_df.iloc[valid_idx].copy()
test_df = temp_df.iloc[test_idx].copy()

train_df.to_csv(rf"dataset\train.csv", index=False, encoding="utf-8-sig")
valid_df.to_csv(rf"dataset\valid.csv", index=False, encoding="utf-8-sig")
test_df.to_csv(rf"dataset\test.csv", index=False, encoding="utf-8-sig")

# for SSL 
csv_path = r"dataset\train.csv"
destination_dir = r"C:\Users\user\Desktop\shitai\train_images"
os.makedirs(destination_dir, exist_ok=True)
df = pd.read_csv(csv_path)
for image_path in df["image_path"].dropna().unique():
    filename = os.path.basename(image_path)
    destination_path = os.path.join(destination_dir, filename)
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        continue
    shutil.copy2(image_path, destination_path)
print("Image copying completed!")