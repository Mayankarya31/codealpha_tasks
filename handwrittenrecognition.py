import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

# Set device (GPU if available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Hyperparameters
batch_size = 64
learning_rate = 0.001
num_epochs = 10

# Data transformation (normalize to mean=0.5, std=0.5 for simplicity)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Function to load dataset (MNIST or EMNIST)
def load_dataset(dataset_type='MNIST'):
    if dataset_type == 'MNIST':
        train_dataset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
        test_dataset = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)
        num_classes = 10
    elif dataset_type == 'EMNIST':
        # Using 'letters' split for A-Z (upper and lower merged into 26 classes)
        train_dataset = torchvision.datasets.EMNIST(root='./data', split='letters', train=True, download=True, transform=transform)
        test_dataset = torchvision.datasets.EMNIST(root='./data', split='letters', train=False, download=True, transform=transform)
        num_classes = 26  # For 'letters'; change to 47 for 'balanced' if needed
    else:
        raise ValueError("Unsupported dataset type. Choose 'MNIST' or 'EMNIST'.")
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader, num_classes

# CNN Model Definition
class CNN(nn.Module):
    def __init__(self, num_classes):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)  # Assuming 28x28 input -> after two pools: 7x7
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)
    
    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7)  # Flatten
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# Training function
def train_model(model, train_loader, criterion, optimizer, num_epochs):
    model.train()
    for epoch in range(num_epochs):
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            if dataset_type == 'EMNIST':
                labels = labels - 1  # EMNIST letters labels start from 1 to 26; adjust to 0-25
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss / len(train_loader):.4f}")

# Evaluation function
def evaluate_model(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            if dataset_type == 'EMNIST':
                labels = labels - 1
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")
    return accuracy

# Prediction function (for a single image tensor)
def predict(model, image):
    model.eval()
    image = image.unsqueeze(0).to(device)  # Add batch dimension
    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output, 1)
    if dataset_type == 'MNIST':
        return predicted.item()  # Digit 0-9
    else:
        return chr(predicted.item() + ord('A'))  # For EMNIST letters, assuming 0-25 -> A-Z

# Main execution
if __name__ == "__main__":
    # Choose dataset: 'MNIST' for digits, 'EMNIST' for letters
    dataset_type = 'MNIST'  # Change to 'EMNIST' as needed
    
    train_loader, test_loader, num_classes = load_dataset(dataset_type)
    
    model = CNN(num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    print(f"Training on {dataset_type} dataset...")
    train_model(model, train_loader, criterion, optimizer, num_epochs)
    
    print("Evaluating model...")
    evaluate_model(model, test_loader)
    
    # Save the model
    torch.save(model.state_dict(), f"{dataset_type}_cnn_model.pth")
    print(f"Model saved as {dataset_type}_cnn_model.pth")
    
    # Example: Load and predict (using a test image)
    example_image, example_label = next(iter(test_loader))
    example_image = example_image[0]  # First image in batch
    predicted = predict(model, example_image)
    print(f"Example Prediction: {predicted} (Actual: {example_label[0].item() if dataset_type == 'MNIST' else chr((example_label[0].item() - 1) + ord('A'))})")
    
    # Optional: Visualize example
    plt.imshow(example_image.cpu().squeeze(), cmap='gray')
    plt.title(f"Predicted: {predicted}")
    plt.show()