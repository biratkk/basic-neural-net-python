import numpy as np
from collections.abc import Callable
from typing import Optional
from data import CustomDataSet


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def normalise(data: np.typing.ArrayLike) -> np.typing.ArrayLike:
    min = np.min(data)
    max = np.max(data)
    result = (data - min) / (max - min)
    print("Result", result)
    return result

def get_relative_frequency_of_target_output(dataset: CustomDataSet):
    # Distribution of numbers in test data
    _, counts = np.unique(dataset.labels, return_counts=True)

    # Calculate relative frequencies (proportions)
    frequencies = counts / len(dataset.labels)
    return frequencies

class Neuron:
    def __init__(self, num_of_neurons_in_previous_layer: int):
        self.bias = np.random.random()
        self.weights = np.random.randn(num_of_neurons_in_previous_layer) * 0.1
        self.previous_layer_input = np.random.ranf(num_of_neurons_in_previous_layer)
        # The output
        self.activation = np.random.random()

    def get_activation(self, previous_layer_input: np.typing.ArrayLike):
        self.previous_layer_input = previous_layer_input
        # print(len(self.previous_layer_input), len(self.weights))
        product = np.dot(previous_layer_input, self.weights)
        self.activation = sigmoid(product + self.bias)
        return self.activation

type LossFunction = Callable[[np.typing.ArrayLike, np.typing.ArrayLike], float]

class NeuralNetwork:
    def __init__(
        self,
        layers: np.typing.ArrayLike,
        input_layer_size: int,
        output_layer_size: int,
        learning_rate: float = 0.0001,
    ):
        self.input_layer_size = input_layer_size
        self.output_layer_size = output_layer_size
        self.learning_rate = learning_rate
        total_neurons_in_each_layer: list[int] = [*layers, output_layer_size]
        self.layers: list[list[Neuron]] = []

        for idx, num_of_neurons_in_layer in enumerate(total_neurons_in_each_layer):
            self.layers.append([])
            for _ in range(num_of_neurons_in_layer):
                # Input layer
                if idx == 0:
                    neuron = Neuron(num_of_neurons_in_previous_layer=input_layer_size)
                # Hidden layer
                else:
                    neuron = Neuron(
                        num_of_neurons_in_previous_layer=total_neurons_in_each_layer[
                            idx - 1
                        ]
                    )
                self.layers[idx].append(neuron)
        print(len(self.layers), len(self.layers[2]))
        pass

    def get_target_output(self, dataset: CustomDataSet, idx: int):
        label: int = dataset.labels[idx]
        return np.array(
            [0 if label != i else 1 for i in range(self.output_layer_size)]
        )
    
    def get_loss(self, dataset: CustomDataSet, output: np.typing.NDArray, image_index: int):
        return self.get_target_output(dataset, image_index) - output
    
    def classify(self, image: np.typing.NDArray):
        output = self.foward_pass(image)
        return np.argmax(output)

    def get_accuracy(self, dataset: CustomDataSet): 
        total_size_of_dataset = dataset.size
        correct_output_count = 0

        images = dataset.images.reshape((-1, dataset.cols * dataset.rows))

        for image_index, _ in enumerate(images):
            input_data = dataset.images.reshape((-1, dataset.cols * dataset.rows))[image_index]
            output = self.classify(input_data)
            is_correct = output == dataset.labels[image_index]
            if is_correct:
                correct_output_count += 1
        
        return 100 * (correct_output_count / total_size_of_dataset)
    

    def foward_pass(self, input_data: np.typing.NDArray):
        """Do a forward pass of the neural net, using the index specified. 
        
        This goes through a singular image, and
        gives an output of what the loss is.

        Returns:
            output (np.Array[np.Array[float]]): the output for the image
        """

    
        output = np.ndarray(shape=(len(self.layers[-1])))

        # Go through each layer in the neural net
        for layer in self.layers:

                # Create an output activation for each neuron
                # Initialise to 0
                output = [0] * len(layer)
                
                # Get the actual activation for each neuron
                for idx, neuron in enumerate(layer):
                    output[idx] = neuron.get_activation(
                        previous_layer_input=input_data
                    )

                input_data = np.array(output)
        return input_data


            

    def back_propogate(self, loss: np.typing.ArrayLike, layer: Optional[int] = None):
        """Back propogation function for a specific layer to the next backwards layer

        Args:
            target_output (np.typing.ArrayLike): The target output for neurons in that layer
            layer (int): The layer to look at. This doesn't need to be filled, if it is none, it starts from the output layer recursively
        """

        if layer == 0:
            return

        if layer is None:
            layer = len(self.layers) - 1

        # Get the activations of the output neurons
        output_neurons = self.layers[layer]

        sum_diff_weight_required_for_each_previous_neuron = np.zeros(
            len(self.layers[layer - 1])
        )

        for idx, neuron in enumerate(output_neurons):
            # Use the derivative of the sigmoid at (x) i.e. the activation to see how much change the loss should apply
            # to this neuron
            change_sensitivity = neuron.activation * (1 - neuron.activation)

            scaled_loss_for_current_neuron = loss[idx] * change_sensitivity

            diff_weight_required_for_each_previous_neuron = (
                neuron.weights * scaled_loss_for_current_neuron
            )
            sum_diff_weight_required_for_each_previous_neuron += (
                diff_weight_required_for_each_previous_neuron
            )

            
            self.layers[layer][idx].weights += (
                scaled_loss_for_current_neuron * self.learning_rate * neuron.previous_layer_input
            )

            self.layers[layer][idx].bias += (
                scaled_loss_for_current_neuron * self.learning_rate
            )

        self.back_propogate(sum_diff_weight_required_for_each_previous_neuron, layer - 1)

        pass

    def train(dataset: CustomDataSet, layers: list[int], EPOCHS: int = 20, learning_rate: float = 0.0001):
        input_layer_size = dataset.cols * dataset.rows
        output_layer_size = 10

        network = NeuralNetwork(
            layers=np.array(layers), # 2 hidden layers of 20 neurons
            input_layer_size=input_layer_size, # Number of pixels in a picture
            output_layer_size=output_layer_size,
            learning_rate=learning_rate
        )

        network.test(dataset, "Pre-Training")

        for i in range(EPOCHS):
            for index, _ in enumerate(dataset.labels):
                image = dataset.images.reshape((-1, dataset.cols * dataset.rows))[index] 
                output = network.foward_pass(image)
                # if index == 0:  # Just print for first image
                #     print("Activations:", output)
                loss = network.get_loss(dataset, output, index)
                network.back_propogate(loss)
            print("EPOCH:", i, f"> Accuracy: {network.get_accuracy(dataset)}%")


        network.test(dataset, "Post-Training")
        return network

    def test(self, dataset: CustomDataSet, test_type: str):
        pct_correct = self.get_accuracy(dataset) 
        print(f"{test_type} Accuracy: {pct_correct}%")
    

