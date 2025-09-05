import argparse
import torch
import os
import numpy as np
from tqdm import tqdm

# 导入我们创建的所有模块
from data_utils import get_data
from models import get_model
from client import Client
from server import Server
from utils import evaluate_model

def main(args):
    """
    主驱动函数
    """
    # --- 1. 设备配置 ---
    if args.device == 'cuda' and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu_id}")
        print(f"Using GPU: {torch.cuda.get_device_name(device)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    # --- 2. 打印所有配置 ---
    print("Running with the following configuration:")
    for key, value in vars(args).items():
        print(f"{key:<25}: {value}")
    
    # --- 3. 加载数据 ---
    print("\n--- Loading Data ---")
    train_loaders, test_loader, model_config = get_data(args)

    # --- 4. 初始化客户端和模型 ---
    print("\n--- Initializing Clients and Models ---")
    clients = []
    for i in range(args.num_clients):
        # 每个客户端都有自己的独立模型实例
        model = get_model(args, model_config)
        client = Client(client_id=i, model=model, train_loader=train_loaders[i], args=args, device=device)
        clients.append(client)

    # --- 5. 初始化服务器 ---
    print(f"\n--- Initializing Server ---")
    server = Server(clients, args, device)
    
    # --- 6. 开始联邦学习主循环 ---
    print("\n--- Starting Federated Learning Process ---")
    round_accuracies = []
    
    for round_num in range(args.num_rounds):
        print(f"\n--- Round {round_num + 1}/{args.num_rounds} ---")

        # 服务器驱动一整个轮次的联邦学习
        server.run_round(round_num + 1)
        
        # 评估所有客户端的平均性能
        accuracies = []
        for client in clients:
            acc = evaluate_model(client.model, test_loader, device)
            accuracies.append(acc)
        
        avg_accuracy = np.mean(accuracies)
        round_accuracies.append(avg_accuracy)
        print(f"  > Round {round_num + 1} finished. Average Client Test Accuracy: {avg_accuracy:.2f}%")
        
        # 每5轮打印一次详细统计
        if (round_num + 1) % 5 == 0:
            print(f"  > Round {round_num + 1} Statistics:")
            print(f"    - Individual accuracies: {[f'{acc:.2f}%' for acc in accuracies]}")
            print(f"    - Accuracy std: {np.std(accuracies):.2f}%")
            print(f"    - Best accuracy so far: {max(round_accuracies):.2f}%")
        
    print("\n--- Federated Learning Process Finished ---")
    print(f"Final average accuracy: {round_accuracies[-1]:.2f}%")
    print(f"Best accuracy achieved: {max(round_accuracies):.2f}%")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="DAFPD: Dynamic Adaptive Federated Prototype Distillation")

    # --- 项目与数据参数 ---
    data_group = parser.add_argument_group("Data and Project Parameters")
    data_group.add_argument('--project_name', type=str, default="DAFPD_Project", help="Name of the project")
    data_group.add_argument('--dataset', type=str, default="CIFAR10", choices=['CIFAR10', 'MNIST'], help="Dataset to use")
    data_group.add_argument('--data_path', type=str, default="./data", help="Path to store dataset")
    data_group.add_argument('--non_iid_alpha', type=float, default=0.1, help="Alpha for Dirichlet distribution for Non-IID data")

    # --- 联邦学习参数 ---
    fl_group = parser.add_argument_group("Federated Learning Parameters")
    fl_group.add_argument('--num_clients', type=int, default=10, help="Number of clients")
    fl_group.add_argument('--num_rounds', type=int, default=50, help="Number of federated learning rounds")
    fl_group.add_argument('--client_ratio', type=float, default=1.0, help="Ratio of clients to participate in each round (0.0-1.0)")

    # --- 训练参数 ---
    train_group = parser.add_argument_group("Training Parameters")
    train_group.add_argument('--local_epochs', type=int, default=5, help="Number of local training epochs")
    train_group.add_argument('--distill_epochs', type=int, default=1, help="Number of distillation and fine-tuning epochs")
    train_group.add_argument('--batch_size', type=int, default=32, help="Batch size for training")
    train_group.add_argument('--lr', type=float, default=0.01, help="Learning rate")

    # --- DAFPD 专属参数 ---
    dafpd_group = parser.add_argument_group("DAFPD Specific Parameters")
    dafpd_group.add_argument('--beta', type=float, default=0.5, help="Weight for distillation loss")
    dafpd_group.add_argument('--num_local_prototypes', type=int, default=5, help="Number of prototypes to generate locally")
    dafpd_group.add_argument('--num_global_prototypes', type=int, default=50, help="Number of global prototypes to generate on server")
    dafpd_group.add_argument('--gmm_covariance_type', type=str, default='diag', 
                            choices=['full', 'tied', 'diag', 'spherical'],
                            help="Covariance type for GMM clustering")
    dafpd_group.add_argument('--epsilon', type=float, default=1e-8, 
                            help="Small constant to avoid division by zero in weighted averaging")
    dafpd_group.add_argument('--feature_dim', type=int, default=128, 
                            help="Feature dimension for model")

    # --- 设备参数 ---
    device_group = parser.add_argument_group("Device Parameters")
    device_group.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'], help="Device to use for training")
    device_group.add_argument('--gpu_id', type=int, default=1, help="ID of the GPU to use if device is cuda")
    
    args = parser.parse_args()
    
    # 运行主函数
    main(args)
