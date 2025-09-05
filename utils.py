import torch
import numpy as np

def evaluate_model(model, test_loader, device):
    """
    在测试集上评估给定模型的准确率。

    :param model: 要评估的模型
    :param test_loader: 测试数据的 DataLoader
    :param device: 计算设备 (cpu or cuda)
    :return: 准确率 (百分比)
    """
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
            
    if total == 0:
        return 0.0
        
    accuracy = 100 * correct / total
    return accuracy

def evaluate_prototype_quality(prototypes, soft_labels):
    """
    评估原型质量。
    
    :param prototypes: 原型数组
    :param soft_labels: 对应的软标签数组
    :return: 质量指标字典
    """
    if len(prototypes) == 0:
        return {"num_prototypes": 0, "avg_entropy": 0.0, "diversity": 0.0}
    
    # 计算软标签的熵（不确定性）
    entropies = []
    for soft_label in soft_labels:
        # 避免log(0)
        soft_label = np.clip(soft_label, 1e-8, 1.0)
        entropy = -np.sum(soft_label * np.log(soft_label))
        entropies.append(entropy)
    
    avg_entropy = np.mean(entropies)
    
    # 计算原型之间的多样性（平均距离）
    if len(prototypes) > 1:
        distances = []
        for i in range(len(prototypes)):
            for j in range(i + 1, len(prototypes)):
                dist = np.linalg.norm(prototypes[i] - prototypes[j])
                distances.append(dist)
        diversity = np.mean(distances)
    else:
        diversity = 0.0
    
    return {
        "num_prototypes": len(prototypes),
        "avg_entropy": avg_entropy,
        "diversity": diversity
    }

def calculate_knowledge_transfer_effectiveness(local_soft_labels, global_soft_labels):
    """
    计算知识传递的有效性。
    
    :param local_soft_labels: 本地模型在全局原型上的输出
    :param global_soft_labels: 全局目标知识
    :return: 知识传递效果指标
    """
    if len(local_soft_labels) == 0 or len(global_soft_labels) == 0:
        return {"kl_divergence": float('inf'), "cosine_similarity": 0.0}
    
    # 计算KL散度
    kl_divs = []
    for local, global_k in zip(local_soft_labels, global_soft_labels):
        # 确保是概率分布
        local = np.clip(local, 1e-8, 1.0)
        global_k = np.clip(global_k, 1e-8, 1.0)
        local = local / np.sum(local)
        global_k = global_k / np.sum(global_k)
        
        kl_div = np.sum(global_k * np.log(global_k / local))
        kl_divs.append(kl_div)
    
    avg_kl_div = np.mean(kl_divs)
    
    # 计算余弦相似度
    cosine_sims = []
    for local, global_k in zip(local_soft_labels, global_soft_labels):
        local_norm = local / np.linalg.norm(local)
        global_norm = global_k / np.linalg.norm(global_k)
        cosine_sim = np.dot(local_norm, global_norm)
        cosine_sims.append(cosine_sim)
    
    avg_cosine_sim = np.mean(cosine_sims)
    
    return {
        "kl_divergence": avg_kl_div,
        "cosine_similarity": avg_cosine_sim
    }

def print_round_statistics(round_num, accuracies, prototype_quality=None, knowledge_transfer=None):
    """
    打印轮次统计信息。
    
    :param round_num: 轮次号
    :param accuracies: 客户端准确率列表
    :param prototype_quality: 原型质量指标
    :param knowledge_transfer: 知识传递效果指标
    """
    print(f"\n--- Round {round_num} Statistics ---")
    print(f"Client Accuracies: {[f'{acc:.2f}%' for acc in accuracies]}")
    print(f"Average Accuracy: {np.mean(accuracies):.2f}%")
    print(f"Accuracy Std: {np.std(accuracies):.2f}%")
    print(f"Min Accuracy: {np.min(accuracies):.2f}%")
    print(f"Max Accuracy: {np.max(accuracies):.2f}%")
    
    if prototype_quality:
        print(f"Prototype Quality:")
        print(f"  - Number of prototypes: {prototype_quality['num_prototypes']}")
        print(f"  - Average entropy: {prototype_quality['avg_entropy']:.4f}")
        print(f"  - Diversity: {prototype_quality['diversity']:.4f}")
    
    if knowledge_transfer:
        print(f"Knowledge Transfer:")
        print(f"  - KL Divergence: {knowledge_transfer['kl_divergence']:.4f}")
        print(f"  - Cosine Similarity: {knowledge_transfer['cosine_similarity']:.4f}")
