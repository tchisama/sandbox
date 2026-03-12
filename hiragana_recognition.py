# Import all the libraries we need
import os            # Used for file path operations
import cv2           # OpenCV - used for reading and processing images
import numpy as np   # NumPy - used for working with arrays/matrices of numbers
import matplotlib.pyplot as plt  # Matplotlib - used for displaying and saving images
import tensorflow as tf  # TensorFlow - the main machine learning library
import urllib.request   # For downloading the dataset
import zipfile         # For extracting the zip file

# TensorFlow Keras components - these help us build neural networks easily
from tensorflow.keras.models import Sequential      # Sequential = a linear stack of layers
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D, Dropout  # Different types of layers
from tensorflow.keras.utils import to_categorical  # Converts labels to one-hot encoding


# =============================================================================
# WHAT IS HIRAGANA?
# =============================================================================
# Hiragana is a Japanese writing system with 46 basic characters.
# Plus 4 additional characters with dakuten/handakuten marks.
# Total: 50 unique characters to recognize!
#
# Dataset info:
# - 1000 images total (20 samples per character)
# - Image size: 83x84 pixels, grayscale
# - Characters: kanaA, kanaI, kanaU, ... (see HIRAGANA_MAP below)
# =============================================================================

# =============================================================================
# HIRAGANA CHARACTER MAPPING
# =============================================================================
# Map from folder/file prefix to actual hiragana character
# kanaA = あ, kanaI = い, kanaU = う, etc.
HIRAGANA_MAP = {
    'kanaA': 'あ', 'kanaI': 'い', 'kanaU': 'う', 'kanaE': 'え', 'kanaO': 'お',
    'kanaKA': 'か', 'kanaKI': 'き', 'kanaKU': 'く', 'kanaKE': 'け', 'kanaKO': 'こ',
    'kanaSA': 'さ', 'kanaSHI': 'し', 'kanaSU': 'す', 'kanaSE': 'せ', 'kanaSO': 'そ',
    'kanaTA': 'た', 'kanaCHI': 'ち', 'kanaTSU': 'つ', 'kanaTE': 'て', 'kanaTO': 'と',
    'kanaNA': 'な', 'kanaNI': 'に', 'kanaNU': 'ぬ', 'kanaNE': 'ね', 'kanaNO': 'の',
    'kanaHA': 'は', 'kanaHI': 'ひ', 'kanaFU': 'ふ', 'kanaHE': 'へ', 'kanaHO': 'ほ',
    'kanaMA': 'ま', 'kanaMI': 'み', 'kanaMU': 'む', 'kanaME': 'め', 'kanaMO': 'も',
    'kanaYA': 'や', 'kanaYU': 'ゆ', 'kanaYO': 'よ',
    'kanaRA': 'ら', 'kanaRI': 'り', 'kanaRU': 'る', 'kanaRE': 'れ', 'kanaRO': 'ろ',
    'kanaWA': 'わ', 'kanaWO': 'を',
    'kanaN': 'ん',
    # Characters with dakuten/handakuten
    'kanaGA': 'が', 'kanaGI': 'ぎ', 'kanaGU': 'ぐ', 'kanaGE': 'げ', 'kanaGO': 'ご',
    'kanaZA': 'ざ', 'kanaJI': 'じ', 'kanaZU': 'ず', 'kanaZE': 'ぜ', 'kanaZO': 'ぞ',
    'kanaDA': 'だ', 'kanaDI': 'ぢ', 'kanaDU': 'づ', 'kanaDE': 'で', 'kanaDO': 'ど',
    'kanaBA': 'ば', 'kanaBI': 'び', 'kanaBU': 'ぶ', 'kanaBE': 'べ', 'kanaBO': 'ぼ',
    'kanaPA': 'ぱ', 'kanaPI': 'ぴ', 'kanaPU': 'ぷ', 'kanaPE': 'ぺ', 'kanaPO': 'ぽ',
}

# List of unique prefixes (character classes)
CHARACTER_CLASSES = sorted(HIRAGANA_MAP.keys())
NUM_CLASSES = len(CHARACTER_CLASSES)


# =============================================================================
# WHAT IS ONE-HOT ENCODING?
# =============================================================================
# Instead of storing labels like "0", "1", "2", we store them as arrays:
#   Character 0 (あ) -> [1, 0, 0, ...]
#   Character 1 (い) -> [0, 1, 0, ...]
# The position of "1" tells us which character it is!
# =============================================================================


def download_dataset():
    """
    Download and extract the hiragana dataset from GitHub.
    
    Returns:
        Path to the extracted dataset folder
    """
    
    # URL to the dataset zip file on GitHub
    url = "https://github.com/inoueMashuu/hiragana-dataset/raw/master/hiragana_images.zip"
    zip_path = "hiragana_images.zip"
    extract_path = "hiragana_images"
    
    # Check if dataset already exists
    if os.path.exists(extract_path) and len(os.listdir(extract_path)) > 0:
        print(f"Dataset already exists at {extract_path}")
        return extract_path
    
    # Download the zip file
    print("Downloading hiragana dataset...")
    urllib.request.urlretrieve(url, zip_path)
    
    # Extract the zip file
    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall('.')
    
    # Clean up zip file
    os.remove(zip_path)
    
    print(f"Dataset downloaded and extracted to {extract_path}")
    return extract_path


def load_data_from_folder(data_path='.'):
    """
    Load the hiragana dataset from a folder.
    
    The folder should contain images named like: kanaA0.jpg, kanaA1.jpg, ..., kanaI0.jpg, etc.
    Where the prefix (kanaA, kanaI, etc.) identifies the hiragana character.
    
    Args:
        data_path: Path to the folder containing hiragana images (default: current directory)
    
    Returns:
        X: NumPy array of images (normalized to 0-1)
        y: NumPy array of labels (one-hot encoded)
    """
    
    images = []
    labels = []
    
    # Loop through all files in the dataset folder
    for filename in os.listdir(data_path):
        # Skip non-image files
        if not filename.endswith('.jpg') and not filename.endswith('.png'):
            continue
        
        # Extract the character prefix from filename
        # Example: "kanaA0.jpg" -> "kanaA"
        # Find which character class this file belongs to by checking prefixes
        char_prefix = None
        for char_class in CHARACTER_CLASSES:
            if filename.startswith(char_class):
                char_prefix = char_class
                break
        
        if char_prefix is None:
            # Skip files that don't match any known character
            print(f"Skipping unknown file: {filename}")
            continue
        
        # Get the label index for this character
        label_idx = CHARACTER_CLASSES.index(char_prefix)
        
        # Load and preprocess the image
        img_path = os.path.join(data_path, filename)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            print(f"Could not load image: {img_path}")
            continue
        
        # Resize to standard size (if needed)
        # The dataset is 83x84, but we'll resize to 64x64 for consistency
        img = cv2.resize(img, (64, 64))
        
        # Normalize pixel values from 0-255 to 0-1
        img = img.astype('float32') / 255.0
        
        # Add to our lists
        images.append(img)
        labels.append(label_idx)
    
    # Convert lists to NumPy arrays
    X = np.array(images)
    y = np.array(labels)
    
    # Reshape to add channel dimension for CNN
    X = X.reshape(-1, 64, 64, 1)
    
    # Convert labels to one-hot encoding
    y = to_categorical(y, NUM_CLASSES)
    
    print(f"Loaded {len(X)} images with {NUM_CLASSES} character classes")
    
    return X, y


def load_data():
    """
    Main function to load the hiragana dataset.
    Assumes images are already in the current directory.
    
    Returns:
        X_train: Training images
        y_train: Training labels
        X_test: Test images
        y_test: Test labels
    """
    
    # Load all data from current directory (where images were extracted)
    X, y = load_data_from_folder('.')
    
    # Split into train/test sets (80/20 split)
    # Since we only have 20 samples per class, we'll use 16 for training, 4 for testing
    from sklearn.model_selection import train_test_split
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    return X_train, y_train, X_test, y_test


def build_model(input_shape=(64, 64, 1), num_classes=50):
    """
    Build a Convolutional Neural Network (CNN) for recognizing hiragana.
    
    CNNs are especially good at image recognition because they can detect
    patterns like edges, curves, and shapes in images.
    
    How it works:
    1. Conv2D layers detect features (edges, curves, etc.)
    2. MaxPooling2D layers reduce image size while keeping important features
    3. Dropout prevents overfitting
    4. Flatten converts 2D image to 1D array
    5. Dense layers make the final prediction
    
    Args:
        input_shape: Shape of input images (height, width, channels)
        num_classes: Number of hiragana characters to recognize
    
    Returns:
        A compiled Keras model ready for training
    """
    
    # Create a sequential model (layers stacked one after another)
    model = Sequential([
        # =================================================================
        # FIRST CONVOLUTIONAL LAYER
        # =================================================================
        # Conv2D = Convolutional 2D layer - scans the image with small filters
        # 32 = number of filters (learned patterns to detect)
        # (3, 3) = filter size (3x3 pixels)
        # activation='relu' = ReLU function: if input is negative, output 0; otherwise keep it
        # input_shape = size of our input images
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        
        # =================================================================
        # FIRST POOLING LAYER
        # =================================================================
        # MaxPooling2D = shrinks the image by taking the maximum value in each 2x2 block
        # (2, 2) = pool size - reduces 64x64 to 32x32
        MaxPooling2D((2, 2)),
        
        # =================================================================
        # SECOND CONVOLUTIONAL LAYER
        # =================================================================
        # More filters (64) to detect more complex patterns
        Conv2D(64, (3, 3), activation='relu'),
        
        # =================================================================
        # SECOND POOLING LAYER
        # =================================================================
        # Reduces 32x32 to 16x16
        MaxPooling2D((2, 2)),
        
        # =================================================================
        # THIRD CONVOLUTIONAL LAYER
        # =================================================================
        # Even more filters (128) for more complex features
        Conv2D(128, (3, 3), activation='relu'),
        
        # =================================================================
        # THIRD POOLING LAYER
        # =================================================================
        # Reduces 16x16 to 8x8
        MaxPooling2D((2, 2)),
        
        # =================================================================
        # DROPOUT LAYER
        # =================================================================
        # Dropout randomly turns off some neurons during training
        # This helps prevent overfitting (memorizing training data)
        # 0.25 = 25% of neurons will be turned off
        Dropout(0.25),
        
        # =================================================================
        # FLATTEN LAYER
        # =================================================================
        # Flatten converts the 2D feature map to a 1D vector
        # Example: 8x8 matrix -> 64 numbers in a row
        Flatten(),
        
        # =================================================================
        # FIRST DENSE LAYER (fully connected)
        # =================================================================
        # Dense = every neuron connects to every neuron in the next layer
        # 256 = number of neurons in this layer
        Dense(256, activation='relu'),
        
        # =================================================================
        # DROPOUT LAYER
        # =================================================================
        # Another dropout layer for more regularization
        Dropout(0.5),
        
        # =================================================================
        # OUTPUT LAYER
        # =================================================================
        # num_classes neurons (one for each hiragana character)
        # activation='softmax' = converts outputs to probabilities that sum to 1
        Dense(num_classes, activation='softmax')
    ])
    
    # Compile the model - prepare it for training
    # optimizer='adam' = Adam optimizer - adjusts weights to minimize loss
    # loss='categorical_crossentropy' = measures how wrong predictions are
    #   (used when we have one-hot encoded labels)
    # metrics=['accuracy'] = track accuracy during training
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model


def train_model(model, X_train, y_train, X_test, y_test, epochs=50):
    """
    Train the neural network on the hiragana dataset.
    
    What is "training"?
    - The model makes predictions on training images
    - It compares predictions to actual labels
    - It adjusts its internal weights to improve predictions
    - This process repeats for multiple "epochs"
    
    Args:
        model: The neural network to train
        X_train: Training images
        y_train: Training labels
        X_test: Test images (for validation)
        y_test: Test labels (for validation)
        epochs: Number of times to go through the entire training set
    
    Returns:
        History object containing training statistics
    """
    
    # Use callbacks to improve training
    # EarlyStopping stops training if validation loss stops improving
    # ModelCheckpoint saves the best model during training
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        ModelCheckpoint('best_hiragana_model.keras', monitor='val_accuracy', save_best_only=True)
    ]
    
    # Fit = train the model
    # batch_size=32 = process 32 images at a time before updating weights
    # verbose=1 = show progress bar during training
    history = model.fit(X_train, y_train,
                       validation_data=(X_test, y_test),
                       epochs=epochs,
                       batch_size=32,
                       callbacks=callbacks,
                       verbose=1)
    
    return history


def preprocess_image(image_path, target_size=(64, 64)):
    """
    Load and preprocess a custom image for prediction.
    
    This converts any handwritten hiragana image into the format
    the neural network expects.
    
    Args:
        image_path: Path to the image file
        target_size: Size to resize the image to (default: 64x64)
    
    Returns:
        Preprocessed image ready for the model, or None if loading failed
    """
    
    # Read the image in grayscale (black and white)
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    # Check if image was loaded successfully
    if img is None:
        return None
    
    # Resize image to target size
    img = cv2.resize(img, target_size)
    
    # Normalize pixel values from 0-255 to 0-1
    img = img.astype('float32') / 255.0
    
    # Reshape to add batch dimension and channel
    # From (64, 64) to (1, 64, 64, 1)
    img = img.reshape(1, target_size[0], target_size[1], 1)
    
    return img


def predict_character(model, image):
    """
    Use the trained model to predict which hiragana character is in an image.
    
    Args:
        model: The trained neural network
        image: Preprocessed image (64x64x1)
    
    Returns:
        character: The predicted hiragana character
        character_name: The romanized name (e.g., 'a', 'i', 'ka')
        confidence: How confident the model is (0-1, higher is better)
    """
    
    # Get model prediction
    prediction = model.predict(image)
    
    # Find which character has the highest probability
    char_idx = np.argmax(prediction)
    
    # Get the character class name (e.g., 'kanaA')
    char_class = CHARACTER_CLASSES[char_idx]
    
    # Get the actual hiragana character (e.g., 'あ')
    character = HIRAGANA_MAP[char_class]
    
    # Get the confidence (probability) of the predicted character
    confidence = np.max(prediction)
    
    return character, char_class, confidence


def visualize_predictions(X_test, y_test, model, num_samples=10):
    """
    Display a grid of test images with their true and predicted labels.
    
    Shows how well the model is doing by comparing predictions to actual labels.
    Green text = correct prediction, Red text = wrong prediction.
    
    Args:
        X_test: Test images
        y_test: True labels for test images
        model: Trained model
        num_samples: How many images to show
    """
    
    # Select random indices from test set
    indices = np.random.choice(len(X_test), min(num_samples, len(X_test)), replace=False).tolist()
    
    # Calculate rows and columns for the grid
    num_samples = len(indices)
    num_cols = 5
    num_rows = (num_samples + num_cols - 1) // num_cols
    
    # Create a figure with subplots
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(15, 3 * num_rows))
    
    # Handle single row case
    if num_rows == 1:
        axes = axes.reshape(1, -1)
    
    # Flatten for easy iteration
    axes = axes.flatten()
    
    # Loop through each subplot
    for i, idx in enumerate(indices):
        # Get the image and reshape from (64, 64, 1) to (64, 64)
        img = X_test[idx].reshape(64, 64)
        
        # Get the true label
        true_idx = np.argmax(y_test[idx])
        true_char_class = CHARACTER_CLASSES[true_idx]
        true_char = HIRAGANA_MAP[true_char_class]
        
        # Prepare image for prediction
        img_input = X_test[idx].reshape(1, 64, 64, 1)
        
        # Get model's prediction
        pred_char, pred_char_class, confidence = predict_character(model, img_input)
        
        # Display the image in grayscale
        axes[i].imshow(img, cmap='gray')
        
        # Set color based on whether prediction was correct
        color = 'green' if true_idx == np.argmax(model.predict(img_input)) else 'red'
        
        # Set title showing true label, predicted label, and confidence
        axes[i].set_title(f'True: {true_char}\nPred: {pred_char}\nConf: {confidence:.2f}', color=color)
        
        # Hide the axis labels
        axes[i].axis('off')
    
    # Hide unused subplots
    for i in range(len(indices), len(axes)):
        axes[i].axis('off')
    
    # Adjust spacing
    plt.tight_layout()
    
    # Save the figure
    plt.savefig('hiragana_predictions.png')
    plt.close()


def save_model(model, path='hiragana_model.keras'):
    """
    Save the trained model to a file so we can use it later.
    
    Args:
        model: The trained model to save
        path: File path to save to
    """
    model.save(path)
    print(f"Model saved to {path}")


def load_saved_model(path='hiragana_model.keras'):
    """
    Load a previously saved model from a file.
    
    Args:
        path: Path to the saved model file
    
    Returns:
        The loaded model, ready for predictions
    """
    return tf.keras.models.load_model(path)


def main():
    """
    Main function that runs the entire hiragana recognition pipeline.
    
    Steps:
    1. Download and load hiragana data
    2. Build the CNN model
    3. Train the model
    4. Evaluate on test data
    5. Visualize predictions
    6. Save the model
    7. Show sample predictions
    """
    
    # Step 1: Load the hiragana dataset
    print("Loading hiragana dataset...")
    X_train, y_train, X_test, y_test = load_data()
    print(f"Loaded {NUM_CLASSES} different hiragana characters")
    
    # Step 2: Build the neural network model
    print("\nBuilding model...")
    model = build_model(input_shape=(64, 64, 1), num_classes=NUM_CLASSES)
    
    # Print model summary
    model.summary()
    
    # Step 3: Train the model on the training data
    print("\nTraining model...")
    history = train_model(model, X_train, y_train, X_test, y_test, epochs=50)
    
    # Step 4: Evaluate the model on test data
    print("\nEvaluating model...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")
    
    # Step 5: Visualize some predictions
    print("\nVisualizing predictions...")
    visualize_predictions(X_test, y_test, model)
    
    # Step 6: Save the trained model
    save_model(model)
    
    # Step 7: Show some example predictions
    print("\nSample predictions on test data:")
    for i in range(5):
        # Pick a random test image
        idx = np.random.randint(0, len(X_test))
        
        # Prepare image for prediction
        img = X_test[idx].reshape(1, 64, 64, 1)
        
        # Get prediction
        char, char_class, confidence = predict_character(model, img)
        
        # Get true label
        true_idx = np.argmax(y_test[idx])
        true_char = HIRAGANA_MAP[CHARACTER_CLASSES[true_idx]]
        
        # Print result
        print(f"Sample {i+1}: True={true_char}, Predicted={char}, Confidence={confidence:.4f}")


# This special line means: "run main() if this file is executed directly"
if __name__ == "__main__":
    main()
