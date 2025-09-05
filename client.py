import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from sklearn.mixture import GaussianMixture

class Client:
    """
    定义客户端的行为。
    实现DAFPD算法中的客户端操作：本地训练、原型生成、知识蒸馏。
    """
    def __init__(self, client_id, model, train_loader, args, device):
        self.id = client_id
        self.model = model.to(device)
        self.train_loader = train_loader
        self.args = args
        self.device = device
        # 使用Adam优化器，添加权重衰减
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.args.lr, weight_decay=1e-4)
        self.criterion = nn.CrossEntropyLoss()

    def receive_round_info(self, round_num):
        """
        接收服务器广播的轮次信息。
        """
        print(f"    Client {self.id}: Received round {round_num}")

    def local_train(self):
        """
        执行本地模型训练。
        使用本地私有数据训练模型，优化交叉熵损失。
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for epoch in range(self.args.local_epochs):
            for data, target in self.train_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                self.optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / max(num_batches, 1)
        print(f"    Client {self.id}: Local training completed. Avg loss: {avg_loss:.4f}")

    def generate_prototypes_and_knowledge(self):
        """
        从本地数据提取特征，生成本地原型和相应的知识（软标签）。
        使用GMM聚类算法生成原型，通过模型头部生成软标签。
        """
        self.model.eval()
        features_list = []
        
        # 1. 提取所有本地数据的特征
        with torch.no_grad():
            for data, _ in self.train_loader:
                data = data.to(self.device)
                features = self.model.feature_extractor(data)
                features_list.append(features.cpu().numpy())
        
        if not features_list:
            print(f"    Client {self.id}: No features extracted. Skipping prototype generation.")
            return None, None
            
        all_features = np.concatenate(features_list, axis=0)
        
        # 如果特征数量少于原型数，无法聚类，直接返回空值
        if all_features.shape[0] < self.args.num_local_prototypes:
            print(f"    Client {self.id}: Insufficient features ({all_features.shape[0]}) for {self.args.num_local_prototypes} prototypes.")
            return None, None

        # 2. 使用 GMM 聚类生成本地原型 (高斯分布的均值)
        try:
            # 调整原型数量，确保不超过特征数量
            actual_num_prototypes = min(self.args.num_local_prototypes, all_features.shape[0])
            
            gmm = GaussianMixture(
                n_components=actual_num_prototypes, 
                random_state=42 + self.id,  # 使用客户端ID作为随机种子，增加多样性
                covariance_type='diag',
                max_iter=100,
                reg_covar=1e-4,  # 添加正则化
                init_params='kmeans'  # 使用kmeans初始化
            )
            gmm.fit(all_features)
            local_prototypes = gmm.means_.astype(np.float32)
            
            # 3. 生成本地知识 (软标签)
            proto_tensor = torch.tensor(local_prototypes).to(self.device)
            with torch.no_grad():
                soft_labels_logits = self.model.head(proto_tensor)
                # 使用 softmax 获取概率分布作为知识
                soft_labels = F.softmax(soft_labels_logits, dim=1)
            
            print(f"    Client {self.id}: Generated {len(local_prototypes)} prototypes successfully.")
            return local_prototypes, soft_labels.cpu().numpy()
            
        except Exception as e:
            print(f"    Client {self.id}: Error in prototype generation: {e}")
            # 如果GMM失败，使用简单的随机采样作为备选
            try:
                print(f"    Client {self.id}: Using random sampling as fallback...")
                actual_num_prototypes = min(self.args.num_local_prototypes, all_features.shape[0])
                indices = np.random.choice(all_features.shape[0], actual_num_prototypes, replace=False)
                local_prototypes = all_features[indices].astype(np.float32)
                
                proto_tensor = torch.tensor(local_prototypes).to(self.device)
                with torch.no_grad():
                    soft_labels_logits = self.model.head(proto_tensor)
                    soft_labels = F.softmax(soft_labels_logits, dim=1)
                
                print(f"    Client {self.id}: Generated {len(local_prototypes)} prototypes using random sampling.")
                return local_prototypes, soft_labels.cpu().numpy()
                
            except Exception as e2:
                print(f"    Client {self.id}: Fallback also failed: {e2}")
                return None, None

    def distill_and_finetune(self, global_knowledge_set):
        """
        使用全局知识进行蒸馏，并结合本地数据进行微调。
        实现基于KL散度的知识蒸馏和加权损失组合。
        """
        if not global_knowledge_set:  # 如果全局知识为空，则不进行蒸馏
            print(f"    Client {self.id}: No global knowledge available. Skipping distillation.")
            return

        self.model.train()
        total_ce_loss = 0.0
        total_distill_loss = 0.0
        num_batches = 0
        
        global_prototypes = torch.tensor(np.array([p for p, _ in global_knowledge_set])).to(self.device)
        target_knowledge = torch.tensor(np.array([k for _, k in global_knowledge_set])).to(self.device)
        
        # 确保target_knowledge是有效的概率分布
        target_knowledge = F.softmax(target_knowledge, dim=1)

        for epoch in range(self.args.distill_epochs):
            for data, target in self.train_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                self.optimizer.zero_grad()

                # 1. 计算本地数据的标准交叉熵损失
                output = self.model(data)
                loss_ce = self.criterion(output, target)

                # 2. 计算基于全局原型的蒸馏损失 (KL散度)
                local_soft_labels_distill = self.model.head(global_prototypes)
                # KLDivLoss 要求输入为 log-probabilities
                loss_distill = nn.KLDivLoss(reduction='batchmean')(
                    F.log_softmax(local_soft_labels_distill, dim=1), 
                    target_knowledge
                )
                
                # 3. 组合损失 - 按照算法描述，蒸馏损失需要归一化
                total_loss = (1 - self.args.beta) * loss_ce + self.args.beta * loss_distill
                
                total_loss.backward()
                self.optimizer.step()
                
                total_ce_loss += loss_ce.item()
                total_distill_loss += loss_distill.item()
                num_batches += 1

        avg_ce_loss = total_ce_loss / max(num_batches, 1)
        avg_distill_loss = total_distill_loss / max(num_batches, 1)
        print(f"    Client {self.id}: Distillation completed. Avg CE loss: {avg_ce_loss:.4f}, Avg distill loss: {avg_distill_loss:.4f}")
