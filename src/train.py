import os
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
import random
from data_loader import load_and_map_data, prepare_splits
from preprocessing import get_data_generators
from model import build_model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

# Set random seeds for reproducibility
def set_seeds(seed=42):
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)

def plot_history(history, save_path='models/training_history.png'):
    """
    Plots training and validation accuracy and loss.
    """
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()

def main():
    set_seeds()
    
    # GPU detection
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"GPUs detection: {len(gpus)} GPU(s) found.")
        for gpu in gpus:
            print(f"  - {gpu}")
    else:
        print("No GPU detected. Training will run on CPU.")

    # Data loading and splitting
    data_dir = "data"
    df = load_and_map_data(data_dir)
    train_df, val_df, test_df = prepare_splits(df)
    
    print(f"Training on {len(train_df)} images, Validating on {len(val_df)} images")

    # Data generators
    train_gen, val_gen, test_gen = get_data_generators(train_df, val_df, test_df)

    # Build model
    model = build_model()

    # Callbacks
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
        ModelCheckpoint('models/skin_model.h5', monitor='val_loss', save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=1e-7, verbose=1)
    ]

    # Train model
    print("Starting training...")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=2, # Reduced for quick verification
        callbacks=callbacks
    )

    # Plot history
    plot_history(history)
    print("Training complete. Best model saved to models/skin_model.h5")

if __name__ == "__main__":
    main()
