import os
import pandas as pd
from sklearn.model_selection import train_test_split
import shutil

# Label Mapping
MALIGNANT_CLASSES = [
    'melanoma',
    'basal cell carcinoma',
    'squamous cell carcinoma'
]

BENIGN_CLASSES = [
    'actinic keratosis',
    'nevus',
    'dermatofibroma',
    'pigmented benign keratosis',
    'seborrheic keratosis',
    'vascular lesion'
]

def load_and_map_data(data_dir):
    """
    Crawls the data directory, maps classes to binary labels, and returns a DataFrame.
    """
    data = []
    # We will search in both 'train' and 'test' subdirectories if they exist
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                label_name = os.path.basename(root)
                if label_name in MALIGNANT_CLASSES:
                    label = 1 # Malignant
                elif label_name in BENIGN_CLASSES:
                    label = 0 # Benign
                else:
                    continue # Should not happen based on dataset description
                
                data.append({
                    'path': os.path.join(root, file),
                    'label': label,
                    'class_name': label_name
                })
    
    return pd.DataFrame(data)

def prepare_splits(df, train_size=0.8, val_size=0.1, test_size=0.1):
    """
    Splits the dataframe into train, validation, and test sets.
    """
    # First split to get train and temp (val+test)
    train_df, temp_df = train_test_split(
        df, 
        train_size=train_size, 
        stratify=df['label'], 
        random_state=42
    )
    
    # Second split to get val and test from temp
    relative_val_size = val_size / (val_size + test_size)
    val_df, test_df = train_test_split(
        temp_df, 
        train_size=relative_val_size, 
        stratify=temp_df['label'], 
        random_state=42
    )
    
    return train_df, val_df, test_df

if __name__ == "__main__":
    DATA_PATH = "data" # Root data dir
    df = load_and_map_data(DATA_PATH)
    print(f"Total images found: {len(df)}")
    print(df['label'].value_counts())
    
    train, val, test = prepare_splits(df)
    print(f"Train size: {len(train)}")
    print(f"Validation size: {len(val)}")
    print(f"Test size: {len(test)}")
    
    # Optionally, we could create fresh directories for these splits if needed,
    # but for training we can just use the paths in the dataframes.
