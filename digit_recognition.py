# Import all the libraries we need
import os            # Used for file path operations (not used directly in this script but imported)
import cv2           # OpenCV - used for reading and processing images
import numpy as np   # NumPy - used for working with arrays/matrices of numbers
import matplotlib.pyplot as plt  # Matplotlib - used for displaying and saving images
import tensorflow as tf  # TensorFlow - the main machine learning library

# TensorFlow Keras components - these help us build neural networks easily
from tensorflow.keras.models import Sequential      # Sequential = a linear stack of layers
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D  # Different types of layers
from tensorflow.keras.datasets import mnist         # MNIST = handwritten digits dataset (0-9)
from tensorflow.keras.utils import to_categorical  # Converts labels to one-hot encoding (explained below)


# =============================================================================
# WHAT IS MNIST DATASET?
# =============================================================================
# MNIST is a famous dataset containing 70,000 handwritten digits (0-9).
# - Training set: 60,000 images (used to teach the model)
# - Test set: 10,000 images (used to check how well the model learned)
# Each image is 28x28 pixels, black and white (grayscale)
# =============================================================================

# =============================================================================
# WHAT IS ONE-HOT ENCODING?
# =============================================================================
# Instead of storing labels like "3", "5", "9", we store them as arrays:
#   Number 3  -> [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
#   Number 5  -> [0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
#   Number 9  -> [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
# The position of "1" tells us which digit it is!
# =============================================================================


def load_data():
    """
    Load the MNIST dataset (handwritten digits).
    This function downloads the data if not already cached.
    
    Returns:
        X_train: 60,000 images for training (28x28 pixels each)
        y_train: 60,000 labels for training images
        X_test: 10,000 images for testing
        y_test: 10,000 labels for test images
    """
    
    # Load MNIST data - this automatically downloads it the first time
    # X_train has shape (60000, 28, 28) - 60k images, each 28x28 pixels
    # y_train has shape (60000,) - 60k labels (numbers 0-9)
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    
    # Normalize pixel values from 0-255 to 0-1
    # This makes training faster and more stable
    # Images are originally stored as numbers 0-255 (black to white)
    # We divide by 255 to get values between 0 and 1
    X_train = X_train.astype('float32') / 255.0
    X_test = X_test.astype('float32') / 255.0
    
    # Reshape images to add a "channel" dimension
    # CNNs need 4 dimensions: (batch_size, height, width, channels)
    # -1 means "figure out this dimension automatically"
    # 1 = 1 channel (grayscale, if it was RGB it would be 3)
    X_train = X_train.reshape(-1, 28, 28, 1)
    X_test = X_test.reshape(-1, 28, 28, 1)
    
    # Convert labels to one-hot encoding (explained in header above)
    # Before: y_train = [3, 5, 9, ...]
    # After:  y_train = [[0,0,0,1,0,0,0,0,0,0], [0,0,0,0,0,1,0,0,0,0], ...]
    y_train = to_categorical(y_train, 10)  # 10 = number of classes (digits 0-9)
    y_test = to_categorical(y_test, 10)
    
    return (X_train, y_train), (X_test, y_test)


def build_model():
    """
    Build a Convolutional Neural Network (CNN) for recognizing digits.
    
    CNNs are特别 good at image recognition because they can detect
    patterns like edges, curves, and shapes in images.
    
    How it works:
    1. Conv2D layers detect features (edges, curves, etc.)
    2. MaxPooling2D layers reduce image size while keeping important features
    3. Flatten converts 2D image to 1D array
    4. Dense layers make the final prediction
    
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
        #   Example: ReLU(-5) = 0, ReLU(3) = 3
        # input_shape=(28, 28, 1) = size of our input images (28x28, 1 channel)
        Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        
        # =================================================================
        # FIRST POOLING LAYER
        # =================================================================
        # MaxPooling2D = shrinks the image by taking the maximum value in each 2x2 block
        # (2, 2) = pool size - reduces 28x28 to 14x14
        # This makes the network faster and reduces overfitting
        MaxPooling2D((2, 2)),
        
        # =================================================================
        # SECOND CONVOLUTIONAL LAYER
        # =================================================================
        # More filters (64) to detect more complex patterns
        Conv2D(64, (3, 3), activation='relu'),
        
        # =================================================================
        # SECOND POOLING LAYER
        # =================================================================
        # Reduces 14x14 to 7x7
        MaxPooling2D((2, 2)),
        
        # =================================================================
        # FLATTEN LAYER
        # =================================================================
        # Flatten converts the 2D feature map to a 1D vector
        # Example: 7x7 matrix -> 49 numbers in a row
        # This prepares data for the dense (fully connected) layers
        Flatten(),
        
        # =================================================================
        # FIRST DENSE LAYER (fully connected)
        # =================================================================
        # Dense = every neuron connects to every neuron in the next layer
        # 128 = number of neurons in this layer
        # activation='relu' = same ReLU function as above
        Dense(128, activation='relu'),
        
        # =================================================================
        # OUTPUT LAYER
        # =================================================================
        # 10 neurons (one for each digit 0-9)
        # activation='softmax' = converts outputs to probabilities that sum to 1
        # Example output: [0.1, 0.0, 0.0, 0.7, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1]
        # This means: 7% chance of 0, 70% chance of 3, etc.
        Dense(10, activation='softmax')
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


def train_model(model, X_train, y_train, X_test, y_test, epochs=5):
    """
    Train the neural network on the MNIST dataset.
    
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
    
    # Fit = train the model
    # batch_size=32 = process 32 images at a time before updating weights
    # verbose=1 = show progress bar during training
    history = model.fit(X_train, y_train,
                       validation_data=(X_test, y_test),  # Check progress on test data
                       epochs=epochs,                       # How many times to train on all data
                       batch_size=32,                       # Process 32 images at once
                       verbose=1)                           # Show progress
    
    return history


def preprocess_image(image_path):
    """
    Load and preprocess a custom image for prediction.
    
    This converts any handwritten digit image into the format
    the neural network expects (28x28 grayscale, normalized).
    
    Args:
        image_path: Path to the image file
    
    Returns:
        Preprocessed image ready for the model, or None if loading failed
    """
    
    # Read the image in grayscale (black and white)
    # cv2.IMREAD_GRAYSCALE = convert to black and white
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    # Check if image was loaded successfully
    # If file doesn't exist or can't be read, img will be None
    if img is None:
        return None
    
    # Resize image to 28x28 (same as MNIST images)
    # cv2.resize takes (width, height), so we use (28, 28)
    img = cv2.resize(img, (28, 28))
    
    # Normalize pixel values from 0-255 to 0-1 (same as training data)
    img = img.astype('float32') / 255.0
    
    # Reshape to add batch dimension and channel
    # From (28, 28) to (1, 28, 28, 1)
    # 1 = batch size (processing one image at a time)
    img = img.reshape(1, 28, 28, 1)
    
    return img


def predict_digit(model, image):
    """
    Use the trained model to predict which digit is in an image.
    
    Args:
        model: The trained neural network
        image: Preprocessed image (28x28x1)
    
    Returns:
        digit: The predicted number (0-9)
        confidence: How confident the model is (0-1, higher is better)
    """
    
    # Get model prediction
    # Returns array of 10 probabilities (one for each digit 0-9)
    # Example: [0.1, 0.0, 0.0, 0.7, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1]
    prediction = model.predict(image)
    
    # Find which digit has the highest probability
    # np.argmax returns the INDEX of the maximum value
    # In our case, index = digit (0-9)
    digit = np.argmax(prediction)
    
    # Get the confidence (probability) of the predicted digit
    # np.max returns the actual maximum value
    confidence = np.max(prediction)
    
    return digit, confidence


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
    # np.random.choice picks random numbers from a range
    # Convert to regular Python int array to avoid indexing issues
    indices = np.random.choice(len(X_test), num_samples, replace=False).tolist()
    
    # Create a figure with subplots (grid of images)
    # 2 rows, 5 columns = 10 images total
    # figsize sets the width and height in inches
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    
    # Flatten the axes array so we can loop through it easily
    # From 2D array [[ax1, ax2], [ax3, ax4]] to 1D [ax1, ax2, ax3, ax4]
    axes = axes.flatten()
    
    # Loop through each subplot/axes and each index
    for i, idx in enumerate(indices):
        # Get the image and reshape from (28, 28, 1) to (28, 28)
        img = X_test[idx].reshape(28, 28)
        
        # Get the true label (convert from one-hot to regular number)
        # np.argmax([0,0,0,1,0,0,0,0,0,0]) = 3
        true_label = np.argmax(y_test[idx])
        
        # Prepare image for prediction (add batch dimension)
        img_input = X_test[idx].reshape(1, 28, 28, 1)
        
        # Get model's prediction
        pred_label, confidence = predict_digit(model, img_input)
        
        # Display the image in grayscale
        axes[i].imshow(img, cmap='gray')
        
        # Set color based on whether prediction was correct
        # Green = correct, Red = wrong
        color = 'green' if true_label == pred_label else 'red'
        
        # Set title showing true label, predicted label, and confidence
        axes[i].set_title(f'True: {true_label}, Pred: {pred_label}\nConf: {confidence:.2f}', color=color)
        
        # Hide the axis labels (tick marks)
        axes[i].axis('off')
    
    # Adjust spacing between subplots
    plt.tight_layout()
    
    # Save the figure to a file
    plt.savefig('predictions.png')
    plt.close()


def save_model(model, path='digit_model.h5'):
    """
    Save the trained model to a file so we can use it later.
    
    Args:
        model: The trained model to save
        path: File path to save to (default: digit_model.h5)
    """
    model.save(path)
    print(f"Model saved to {path}")


def load_saved_model(path='digit_model.h5'):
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
    Main function that runs the entire digit recognition pipeline.
    
    Steps:
    1. Load MNIST data
    2. Build the CNN model
    3. Train the model
    4. Evaluate on test data
    5. Visualize predictions
    6. Save the model
    7. Show sample predictions
    """
    
    # Step 1: Load the MNIST dataset
    print("Loading MNIST data...")
    (X_train, y_train), (X_test, y_test) = load_data()
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    # Step 2: Build the neural network model
    print("\nBuilding model...")
    model = build_model()
    
    # Print a summary of the model architecture
    # This shows all the layers and how many parameters (weights) there are
    model.summary()
    
    # Step 3: Train the model on the training data
    print("\nTraining model...")
    history = train_model(model, X_train, y_train, X_test, y_test, epochs=5)
    
    # Step 4: Evaluate the model on test data
    print("\nEvaluating model...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")  # Format to 4 decimal places
    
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
        img = X_test[idx].reshape(1, 28, 28, 1)
        
        # Get prediction
        digit, confidence = predict_digit(model, img)
        
        # Get true label
        true_label = np.argmax(y_test[idx])
        
        # Print result
        print(f"Sample {i+1}: True={true_label}, Predicted={digit}, Confidence={confidence:.4f}")


# This special line means: "run main() if this file is executed directly"
# It prevents the code from running if we import this file as a module
if __name__ == "__main__":
    main()
