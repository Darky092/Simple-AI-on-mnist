import numpy as np
import matplotlib.pyplot as plt
import random


# load dataset
def load_dataset(path: str):
    with np.load(path) as archive:
        pixel_data = archive['x_train'].astype("float32") / 255
        pixel_data = pixel_data.reshape(pixel_data.shape[0], pixel_data.shape[1] * pixel_data.shape[2])
        class_labels = archive['y_train']
        one_hot_labels = np.eye(10)[class_labels]
        return pixel_data, one_hot_labels


training_images, training_labels = load_dataset("////")

# random weights
input_to_hidden_weights = np.random.uniform(-0.5, 0.5, (20, 784))
hidden_to_output_weights = np.random.uniform(-0.5, 0.5, (10, 20))

# bias weights
input_to_hidden_bias = np.zeros((20, 1))
hidden_to_output_bias = np.zeros((10, 1))

num_epochs = 3
total_loss = 0
correct_predictions = 0
learning_rate = 0.01  

for epoch_index in range(num_epochs):
    print(f"Epoch №{epoch_index + 1}")

    for single_image, true_label in zip(training_images, training_labels):
        reshaped_image = np.reshape(single_image, (-1, 1))
        reshaped_label = np.reshape(true_label, (-1, 1))

        # Forward propagation
        hidden_layer_input = input_to_hidden_bias + input_to_hidden_weights @ reshaped_image
        hidden_layer_output = 1 / (1 + np.exp(-hidden_layer_input))  # sigmoid

        # Forward propagation (to output layer)
        output_layer_input = hidden_to_output_bias + hidden_to_output_weights @ hidden_layer_output
        network_output = 1 / (1 + np.exp(-output_layer_input))

        # Loss / Error calculation
        total_loss += (1 / len(network_output)) * np.sum((network_output - reshaped_label) ** 2, axis=0)
        correct_predictions += int(np.argmax(network_output) == np.argmax(reshaped_label))

        # Backpropagation
        output_error = network_output - reshaped_label
        hidden_to_output_weights += -learning_rate * output_error @ np.transpose(hidden_layer_output)
        hidden_to_output_bias += -learning_rate * output_error

        # Backpropagation (to hidden layer)
        hidden_error = np.transpose(hidden_to_output_weights) @ output_error * (hidden_layer_output * (1 - hidden_layer_output))
        input_to_hidden_weights += -learning_rate * hidden_error @ np.transpose(reshaped_image)
        input_to_hidden_bias += -learning_rate * hidden_error

    sample_count = len(training_images)
    print(f"Loss: {total_loss / sample_count:.5f}")
    print(f"Accuracy: {correct_predictions / sample_count * 100:.3f}%")
    total_loss = 0
    correct_predictions = 0

  


sample_image = random.choice(training_images)

# predict
input_vector = np.reshape(sample_image, (-1, 1))

# forward propagation 
hidden_input = input_to_hidden_bias + input_to_hidden_weights @ input_vector
hidden_activation = 1 / (1 + np.exp(-hidden_input))  # sigmoid

# Forward propagation
final_input = hidden_to_output_bias + hidden_to_output_weights @ hidden_activation
final_output = 1 / (1 + np.exp(-final_input))
    
plt.imshow(sample_image.reshape(28, 28), cmap="gray")
plt.title(f"NN suggests the number is: {final_output.argmax()}")
plt.show()