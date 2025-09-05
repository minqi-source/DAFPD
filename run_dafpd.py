#!/usr/bin/env python3
"""
DAFPD 算法运行脚本
提供不同配置的预设参数，方便快速测试
"""

import subprocess
import sys
import os

def run_experiment(experiment_name, args_list):
    """
    运行实验
    
    :param experiment_name: 实验名称
    :param args_list: 参数列表
    """
    print(f"\n{'='*60}")
    print(f"Running Experiment: {experiment_name}")
    print(f"{'='*60}")
    
    cmd = [sys.executable, "main.py"] + args_list
    print(f"Command: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=False)
        print(f"\nExperiment '{experiment_name}' completed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"\nExperiment '{experiment_name}' failed with return code {e.returncode}")
    except KeyboardInterrupt:
        print(f"\nExperiment '{experiment_name}' interrupted by user")

def main():
    """主函数"""
    print("DAFPD Algorithm Runner")
    print("Available experiments:")
    print("1. Quick test (MNIST, 2 clients, 5 rounds)")
    print("2. Small scale (CIFAR10, 5 clients, 10 rounds)")
    print("3. Medium scale (CIFAR10, 10 clients, 20 rounds)")
    print("4. Large scale (CIFAR10, 20 clients, 50 rounds)")
    print("5. Non-IID test (CIFAR10, 10 clients, 20 rounds, alpha=0.1)")
    print("6. Custom experiment")
    
    choice = input("\nSelect experiment (1-6): ").strip()
    
    if choice == "1":
        # 快速测试
        args = [
            "--dataset", "MNIST",
            "--num_clients", "2",
            "--num_rounds", "5",
            "--local_epochs", "2",
            "--distill_epochs", "1",
            "--num_local_prototypes", "3",
            "--num_global_prototypes", "10",
            "--feature_dim", "64"
        ]
        run_experiment("Quick Test", args)
        
    elif choice == "2":
        # 小规模测试
        args = [
            "--dataset", "CIFAR10",
            "--num_clients", "5",
            "--num_rounds", "10",
            "--local_epochs", "3",
            "--distill_epochs", "1",
            "--num_local_prototypes", "5",
            "--num_global_prototypes", "20",
            "--feature_dim", "128"
        ]
        run_experiment("Small Scale", args)
        
    elif choice == "3":
        # 中等规模测试
        args = [
            "--dataset", "CIFAR10",
            "--num_clients", "10",
            "--num_rounds", "20",
            "--local_epochs", "5",
            "--distill_epochs", "1",
            "--num_local_prototypes", "5",
            "--num_global_prototypes", "50",
            "--feature_dim", "128"
        ]
        run_experiment("Medium Scale", args)
        
    elif choice == "4":
        # 大规模测试
        args = [
            "--dataset", "CIFAR10",
            "--num_clients", "20",
            "--num_rounds", "50",
            "--local_epochs", "5",
            "--distill_epochs", "1",
            "--num_local_prototypes", "5",
            "--num_global_prototypes", "100",
            "--feature_dim", "256"
        ]
        run_experiment("Large Scale", args)
        
    elif choice == "5":
        # Non-IID测试
        args = [
            "--dataset", "CIFAR10",
            "--num_clients", "10",
            "--num_rounds", "20",
            "--local_epochs", "5",
            "--distill_epochs", "1",
            "--num_local_prototypes", "5",
            "--num_global_prototypes", "50",
            "--feature_dim", "128",
            "--non_iid_alpha", "0.1"
        ]
        run_experiment("Non-IID Test", args)
        
    elif choice == "6":
        # 自定义实验
        print("\nCustom experiment parameters:")
        dataset = input("Dataset (MNIST/CIFAR10) [CIFAR10]: ").strip() or "CIFAR10"
        num_clients = input("Number of clients [10]: ").strip() or "10"
        num_rounds = input("Number of rounds [20]: ").strip() or "20"
        local_epochs = input("Local epochs [5]: ").strip() or "5"
        distill_epochs = input("Distill epochs [1]: ").strip() or "1"
        num_local_prototypes = input("Local prototypes [5]: ").strip() or "5"
        num_global_prototypes = input("Global prototypes [50]: ").strip() or "50"
        feature_dim = input("Feature dimension [128]: ").strip() or "128"
        non_iid_alpha = input("Non-IID alpha [0.1]: ").strip() or "0.1"
        
        args = [
            "--dataset", dataset,
            "--num_clients", num_clients,
            "--num_rounds", num_rounds,
            "--local_epochs", local_epochs,
            "--distill_epochs", distill_epochs,
            "--num_local_prototypes", num_local_prototypes,
            "--num_global_prototypes", num_global_prototypes,
            "--feature_dim", feature_dim,
            "--non_iid_alpha", non_iid_alpha
        ]
        run_experiment("Custom", args)
        
    else:
        print("Invalid choice. Exiting.")

if __name__ == "__main__":
    main()
