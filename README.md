# Basic Neural Net from Scratch

This is my implementation of a basic neural net from scratch. The `nn.py` file is where the `NeuralNet` class is.

This implementation has reached around 89.5% accuracy in training data and around 89.42% accuracy in test data.

This was also a challenge to myself - I did not use AI to write any code in the notebooks. The only place I used AI
is to write the `custom_drawn_number.py` file, which I am using for testing purposes to draw a number then see how
well the neural net classifies it. 

This is NOT an optimized version of the neural net, but instead my way of understanding and making the inner workings
of neural nets click in my brain.

### What this neural net has:
1. Sigmoid based activation functions
1. Back propogation, with sigmoid derivation function based activation
1. Custom EPOCH and hidden layer configuration.
1. A custom data loader in `data.py` which loads the labels and images into a `CustomDataset` class.

### What I want to do next:
1. Save the weights and biases in a seperate file, which the neural net can "load" from file(s).
This also involves transforming the neural net to use matrices instead of custom `Neuron` classes,
so that training can be onboarded to the GPU.
1. Optimise the `NeuralNet` class so that the input it takes in is not "just" an image.
Right now it is a MNIST dataset classifier which has some hardcoded functions to extract the
image out of the dataset. Making the input general to neurons means, I can test this on
any labelled dataset to see how it performs. The next one I want to do is a "cat" and "dog" classifier.