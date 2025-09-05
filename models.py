import torch
import torch.nn as nn

class CNN_MNIST(nn.Module):
    """
    适用于 MNIST 数据集的卷积神经网络 (1x28x28)。
    模型结构被划分为 feature_extractor 和 head。
    """
    def __init__(self, feature_dim=128, num_classes=10):
        super(CNN_MNIST, self).__init__()
        
        # 特征提取器部分
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2), # -> 14x14
            nn.Conv2d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2), # -> 7x7
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, feature_dim),
            nn.ReLU(inplace=True)
        )
        
        # 分类头部分
        self.head = nn.Linear(feature_dim, num_classes)

    def forward(self, x):
        features = self.feature_extractor(x)
        outputs = self.head(features)
        return outputs

class CNN_CIFAR(nn.Module):
    """
    适用于 CIFAR-10 数据集的卷积神经网络 (3x32x32)。
    模型结构被划分为 feature_extractor 和 head。
    """
    def __init__(self, feature_dim=128, num_classes=10):
        super(CNN_CIFAR, self).__init__()
        
        # 特征提取器部分
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2), # -> 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2), # -> 8x8
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, feature_dim),
            nn.ReLU(inplace=True)
        )
        
        # 分类头部分
        self.head = nn.Linear(feature_dim, num_classes)

    def forward(self, x):
        features = self.feature_extractor(x)
        outputs = self.head(features)
        return outputs

def get_model(args, model_config):
    """
    根据配置返回相应的模型实例。
    :param args: 命令行解析的参数，用于获取DAFPD特定的模型维度
    :param model_config: 从数据集中获取的配置，如类别数和通道数
    """
    dataset_name = args.dataset
    
    if dataset_name == 'CIFAR10':
        model = CNN_CIFAR(
            feature_dim=args.feature_dim,
            num_classes=model_config['num_classes']
        )
    elif dataset_name == 'MNIST':
        model = CNN_MNIST(
            feature_dim=args.feature_dim,
            num_classes=model_config['num_classes']
        )
    else:
        raise ValueError(f"Unsupported dataset for model selection: {dataset_name}")
    
    return model

if __name__ == '__main__':
    # --- 这是一个简单的测试，模拟 argparse 的行为 ---
    from argparse import Namespace
    
    # --- 测试 MNIST 模型 ---
    print("--- Testing MNIST Model ---")
    mnist_args = Namespace(dataset='MNIST', feature_dim=128)
    mnist_model_config = {'num_classes': 10}
    mnist_model = get_model(mnist_args, mnist_model_config)
    print(mnist_model)
    dummy_input_mnist = torch.randn(32, 1, 28, 28)
    output = mnist_model(dummy_input_mnist)
    print(f"MNIST model output shape: {output.shape}")

    print("\n" + "="*30 + "\n")

    # --- 测试 CIFAR-10 模型 ---
    print("--- Testing CIFAR-10 Model ---")
    cifar_args = Namespace(dataset='CIFAR10', feature_dim=128)
    cifar_model_config = {'num_classes': 10}
    cifar_model = get_model(cifar_args, cifar_model_config)
    print(cifar_model)
    dummy_input_cifar = torch.randn(32, 3, 32, 32)
    output = cifar_model(dummy_input_cifar)
    print(f"CIFAR-10 model output shape: {output.shape}")
