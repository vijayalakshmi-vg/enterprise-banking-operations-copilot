
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import LabelEncoder

train_url = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv"

train_df = pd.read_csv(train_url)

label_encoder = LabelEncoder()
label_encoder.fit(train_df["category"])

save_dir = Path("models/distilbert_banking77")
save_dir.mkdir(parents=True, exist_ok=True)

np.save(save_dir / "label_classes.npy", label_encoder.classes_)

print("Number of classes:", len(label_encoder.classes_))
print("Saved to:", save_dir / "label_classes.npy")
