import torch
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

def partition_data_dirichlet(dataset, num_clients, alpha):
    """
    使用狄利克雷分布将数据集划分为 Non-IID 的子集。

    :param dataset: 要划分的完整数据集
    :param num_clients: 客户端数量
    :param alpha: 狄利克雷分布的 alpha 参数
    :return: 一个列表，其中每个元素是分配给一个客户端的数据索引列表
    """
    try:
        labels = dataset.targets.numpy()
    except AttributeError:
        labels = np.array([sample[1] for sample in dataset])

    num_classes = len(np.unique(labels))
    client_indices = [[] for _ in range(num_clients)]
    
    # 每个类别的数据索引
    class_indices = [np.where(labels == i)[0] for i in range(num_classes)]
    
    # 使用狄利克雷分布为每个类别在所有客户端上生成一个分布
    # label_distribution 的形状是 (num_classes, num_clients)
    label_distribution = np.random.dirichlet([alpha] * num_clients, num_classes)
    
    # 分配索引
    for c in range(num_classes):
        class_idx = class_indices[c]
        # 防止因数据量过少导致无法分配
        if len(class_idx) == 0:
            continue
            
        np.random.shuffle(class_idx)
        
        # 计算每个客户端应该获得的该类别样本数量
        proportions = np.cumsum(label_distribution[c])
        splits = np.split(class_idx, (proportions[:-1] * len(class_idx)).astype(int))
        
        for i in range(num_clients):
            client_indices[i].extend(splits[i])
            
    # 打乱每个客户端内部的数据顺序
    for i in range(num_clients):
        np.random.shuffle(client_indices[i])
        
    return client_indices


def get_data(args):
    """
    根据命令行参数加载数据、进行分区，并返回DataLoaders。

    :param args: argparse 解析后的参数
    :return: (train_loaders, test_loader, model_config)
    """
    print(f"Loading dataset: {args.dataset}")
    
    if args.dataset == 'MNIST':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        train_dataset = datasets.MNIST(root=args.data_path, train=True, download=True, transform=transform)
        test_dataset = datasets.MNIST(root=args.data_path, train=False, download=True, transform=transform)
        
        model_config = {'num_classes': 10, 'in_channels': 1}

    elif args.dataset == 'CIFAR10':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        train_dataset = datasets.CIFAR10(root=args.data_path, train=True, download=True, transform=transform)
        test_dataset = datasets.CIFAR10(root=args.data_path, train=False, download=True, transform=transform)
        
        model_config = {'num_classes': 10, 'in_channels': 3}
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    # 划分训练数据
    client_indices = partition_data_dirichlet(train_dataset, args.num_clients, args.non_iid_alpha)

    # 创建 DataLoaders
    train_loaders = []
    for indices in client_indices:
        client_dataset = Subset(train_dataset, indices)
        loader = DataLoader(client_dataset, batch_size=args.batch_size, shuffle=True)
        train_loaders.append(loader)

    test_loader = DataLoader(test_dataset, batch_size=args.batch_size * 2, shuffle=False)
    
    print(f"Data loading complete. Number of clients: {len(train_loaders)}")
    return train_loaders, test_loader, model_config

if __name__ == '__main__':
    from argparse import Namespace
    
    print("--- Testing MNIST Data Utils ---")
    mnist_args = Namespace(
        dataset='MNIST', data_path='./data', num_clients=5, 
        non_iid_alpha=0.1, batch_size=32
    )
    mnist_train_loaders, mnist_test_loader, mnist_model_cfg = get_data(mnist_args)
    print(f"Generated {len(mnist_train_loaders)} MNIST client train loaders.")
    print(f"Data samples in first client loader: {len(mnist_train_loaders[0].dataset)}")
    print(f"Returned model config: {mnist_model_cfg}")
    # 检查一个batch
    for data, label in mnist_train_loaders[0]:
        print(f"Batch data shape: {data.shape}, Batch label shape: {label.shape}")
        break

    print("\n" + "="*30 + "\n")
    
    print("--- Testing CIFAR10 Data Utils ---")
    cifar_args = Namespace(
        dataset='CIFAR10', data_path='./data', num_clients=10, 
        non_iid_alpha=0.5, batch_size=32
    )
    cifar_train_loaders, cifar_test_loader, cifar_model_cfg = get_data(cifar_args)
    print(f"Generated {len(cifar_train_loaders)} CIFAR10 client train loaders.")
    print(f"Data samples in first client loader: {len(cifar_train_loaders[0].dataset)}")
    print(f"Returned model config: {cifar_model_cfg}")
    # 检查一个batch
    for data, label in cifar_train_loaders[0]:
        print(f"Batch data shape: {data.shape}, Batch label shape: {label.shape}")
        break