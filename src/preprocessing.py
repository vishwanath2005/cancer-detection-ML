# Deferred imports to prevent segmentation faults

def get_data_generators(train_df, val_df, test_df, image_size=(224, 224), batch_size=32):
    import tensorflow as tf
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    """
    Creates augmentation and data generators for train, validation, and test sets.
    """
    
    # Training Generator with Augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest'
    )
    
    # Validation and Test Generators (only rescaling)
    val_test_datagen = ImageDataGenerator(rescale=1./255)
    
    train_generator = train_datagen.flow_from_dataframe(
        dataframe=train_df,
        x_col='path',
        y_col='label',
        target_size=image_size,
        batch_size=batch_size,
        class_mode='raw', # Using raw labels as they are already binary integers
        shuffle=True
    )
    
    val_generator = val_test_datagen.flow_from_dataframe(
        dataframe=val_df,
        x_col='path',
        y_col='label',
        target_size=image_size,
        batch_size=batch_size,
        class_mode='raw',
        shuffle=False
    )
    
    test_generator = val_test_datagen.flow_from_dataframe(
        dataframe=test_df,
        x_col='path',
        y_col='label',
        target_size=image_size,
        batch_size=batch_size,
        class_mode='raw',
        shuffle=False
    )
    
    return train_generator, val_generator, test_generator

def preprocess_image(image_path, target_size=(224, 224)):
    """
    Utility to load and preprocess a single image for inference.
    """
    import tensorflow as tf
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=target_size)
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = img_array / 255.0  # Normalize
    img_array = tf.expand_dims(img_array, 0) # Create batch axis
    return img_array
