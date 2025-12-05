import math
from scipy import sparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from recommender import SignGraphRecommender
from conf import OptionConf
from graph import sign_next_batch_pairwise, TorchGraphInterface
from loss_torch import bpr_loss, l2_reg_loss, InfoNCE ,js_div_loss, kl_div_loss, pos_js_div_loss
import numpy as np
import random
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
import seaborn as sns
import os
import time

class SDCGCL_DualFuse(SignGraphRecommender):
    def __init__(self, conf, pos_training_set, neg_training_set, training_set, test_set):
        super(SDCGCL_DualFuse, self).__init__(conf, pos_training_set, neg_training_set, training_set, test_set)
        args = OptionConf(self.config['SDCGCL_DualFuse'])
        gpu_id = int(args['-gpu']) if '-gpu' in str(args) else 0
        self.device = f'cuda:{gpu_id}'
        
        self.cl_rate = float(args['-lambda'])
        self.eps = float(args['-eps'])
        self.alpha = float(args['-alpha'])
        self.temp = float(args['-tau'])
        self.n_layers = int(args['-n_layer'])
        self.layer_cl = int(args['-l*'])
        self.model = DualFuse_Encoder(self.data, self.emb_size, self.eps, 
                                        self.n_layers, self.layer_cl, self.alpha, self.device)
        self.dist_weight = float(args['-beta'])
        self.warm_up = float(args['-warm_up'])
        self.gamma = float(args['-gamma'])
        self.neg_filter_ratio = 0.1
        self.use_full_graph = True
        self.current_sample_idx = 0
        
    def train(self):
        model = self.model.to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lRate)
        
        for epoch in range(self.maxEpoch):
            if epoch <= self.warm_up:
                self.use_full_graph = True
                model.update_neg_adj(self.data.neg_norm_adj)
            else:
                self.use_full_graph = False
                sampled_neg_adj = self.data.get_neg_graph_sample(self.current_sample_idx)
                model.update_neg_adj(sampled_neg_adj)
                self.current_sample_idx = (self.current_sample_idx + 1) % len(self.data.neg_graph_samples)
            
            epoch_start_time = time.time()
            batch_times = []
            for n, batch in enumerate(sign_next_batch_pairwise(self.data, self.batch_size)):
                batch_start_time = time.time()
                user_idx, pos_idx, neg_idx, user2_idx, pos2_idx, neg2_idx, user_pos_items_idx, item_pos_users_idx, user_neg_items_idx, item_neg_users_idx = batch
                rec_user_emb, rec_item_emb, pos_cl_user_emb, pos_cl_item_emb, neg_rec_user_emb, neg_rec_item_emb, neg_cl_user_emb, neg_cl_item_emb = model(True)
                user_emb, pos_item_emb, neg_item_emb = rec_user_emb[user_idx], rec_item_emb[pos_idx], rec_item_emb[neg_idx]
                neg_user_emb, neg_pos_item_emb, neg_neg_item_emb = neg_rec_user_emb[user2_idx], neg_rec_item_emb[pos2_idx], neg_rec_item_emb[neg2_idx]
                
                rec_loss = (1 - self.gamma) * bpr_loss(user_emb, pos_item_emb, neg_item_emb)
                cl_loss = (1 - self.alpha) * (InfoNCE(rec_user_emb[user_idx], pos_cl_user_emb[user_idx], self.temp) + InfoNCE(rec_item_emb[pos_idx], pos_cl_item_emb[pos_idx], self.temp))
                
                if len(user2_idx)>0:
                    
                    rec_loss += self.gamma * bpr_loss(neg_user_emb, neg_pos_item_emb, neg_neg_item_emb)
                
                    cl_loss += self.alpha * (InfoNCE(neg_rec_user_emb[user2_idx], neg_cl_user_emb[user2_idx], self.temp) + InfoNCE(neg_rec_item_emb[pos2_idx], neg_cl_item_emb[pos2_idx], self.temp))

            
                dist_loss = 0
                
                if len(user_pos_items_idx) > 0:
                    k = 20  
                    max_len = 32  
                    
                    pos_items_padded = []
                    neg_items_padded = []
                    
                    for pos_items, neg_items in zip(user_pos_items_idx[:k], user_neg_items_idx[:k]):

                        if len(pos_items) >= max_len:
                            pos_sample = random.sample(pos_items, max_len)
                        else:
                            pos_sample = pos_items + random.choices(pos_items, k=max_len-len(pos_items))
                            
                        if len(neg_items) >= max_len:
                            neg_sample = random.sample(neg_items, max_len)
                        else:
                            neg_sample = neg_items + random.choices(neg_items, k=max_len-len(neg_items))
                            
                        pos_items_padded.append(pos_sample)
                        neg_items_padded.append(neg_sample)
                    
                    pos_items_matrix = torch.tensor(pos_items_padded).to(self.device)  # [k, max_len]
                    neg_items_matrix = torch.tensor(neg_items_padded).to(self.device)  # [k, max_len]
                    
                    pos_scores = torch.matmul(rec_user_emb[user_idx[:k]], rec_item_emb[pos_items_matrix].transpose(1,2))
                    neg_scores = torch.matmul(neg_rec_user_emb[user_idx[:k]], neg_rec_item_emb[neg_items_matrix].transpose(1,2))
                    
                    pos_prob = F.softmax(pos_scores, dim=1)
                    neg_prob = F.softmax(neg_scores, dim=1)
                    dist_loss = pos_js_div_loss(pos_prob, neg_prob)

                if len(item_pos_users_idx) > 0:
                    pos_users_padded = []
                    neg_users_padded = []
                    
                    for pos_users, neg_users in zip(item_pos_users_idx[:k], item_neg_users_idx[:k]):
                        if len(pos_users) >= max_len:
                            pos_sample = random.sample(pos_users, max_len)
                        else:
                            pos_sample = pos_users + random.choices(pos_users, k=max_len-len(pos_users))
                            
                        if len(neg_users) >= max_len:
                            neg_sample = random.sample(neg_users, max_len)
                        else:
                            neg_sample = neg_users + random.choices(neg_users, k=max_len-len(neg_users))
                            
                        pos_users_padded.append(pos_sample)
                        neg_users_padded.append(neg_sample)
                    
                    pos_users_matrix = torch.tensor(pos_users_padded).to(self.device)
                    neg_users_matrix = torch.tensor(neg_users_padded).to(self.device)
                    
                    pos_scores = torch.matmul(rec_item_emb[pos_idx[:k]], rec_user_emb[pos_users_matrix].transpose(1,2))
                    neg_scores = torch.matmul(neg_rec_item_emb[pos_idx[:k]], neg_rec_user_emb[neg_users_matrix].transpose(1,2))
                    
                    pos_prob = F.softmax(pos_scores, dim=1)
                    neg_prob = F.softmax(neg_scores, dim=1)
                    dist_loss += pos_js_div_loss(pos_prob, neg_prob)

                cl_loss = self.cl_rate * (cl_loss + self.dist_weight * dist_loss)
                batch_loss = rec_loss + l2_reg_loss(self.reg, user_emb, pos_item_emb) + cl_loss
                optimizer.zero_grad()
                batch_loss.backward()
                optimizer.step()
                
                batch_end_time = time.time()
                batch_time = batch_end_time - batch_start_time
                batch_times.append(batch_time)

                if n%100==0 and n>0:
                    print('training:', epoch + 1, 'batch', n, 'rec_loss:', rec_loss.item(), 'cl_loss', cl_loss.item())
            
            with torch.no_grad():
                model.update_neg_adj(self.data.neg_norm_adj)
                pos_user_all, pos_item_all, neg_user_all, neg_item_all = model(False)
                self.user_emb = pos_user_all
                self.item_emb = pos_item_all
                self.neg_user_emb = neg_user_all
                self.neg_item_emb = neg_item_all
                
            self.fast_evaluation(epoch)
            
            epoch_end_time = time.time()
            epoch_time = epoch_end_time - epoch_start_time
            avg_batch_time = sum(batch_times) / len(batch_times)
            print(f'Epoch {epoch + 1} completed in {epoch_time:.2f}s, average batch time: {avg_batch_time:.4f}s')

                
        
        self.user_emb, self.item_emb, self.neg_user_emb, self.neg_item_emb = self.best_user_emb, self.best_item_emb, self.best_neg_user_emb, self.best_neg_item_emb

    def save(self):
        with torch.no_grad():
            self.best_user_emb, self.best_item_emb, self.best_neg_user_emb, self.best_neg_item_emb = self.model.forward()

    def predict(self, u):
        u = self.data.get_user_id(u)
        pos_score = torch.matmul(self.user_emb[u], self.item_emb.transpose(0, 1))
        neg_score = torch.matmul(self.neg_user_emb[u], self.neg_item_emb.transpose(0, 1))
        
        user_neg_items, _ = self.data.neg_user_rated(self.data.id2user[u])
        user_neg_num = len(user_neg_items)
        
        if user_neg_num > 0:
            pos_score = pos_score - self.neg_filter_ratio * neg_score
        
        return pos_score.cpu().numpy()
    
    def sample_data(self, data, n_samples):
        """
        Randomly sample n_samples items from data
        """
        if len(data) > n_samples:
            indices = np.random.choice(len(data), n_samples, replace=False)
            return data[indices]
        return data
    

class DualFuse_Encoder(nn.Module):
    def __init__(self, data, emb_size, eps, n_layers, layer_cl, alpha, device):
        super(DualFuse_Encoder, self).__init__()
        self.data = data
        self.eps = eps
        self.emb_size = emb_size
        self.n_layers = n_layers
        self.layer_cl = layer_cl
        self.alpha = alpha
        self.pos_norm_adj = data.pos_norm_adj
        self.neg_norm_adj = data.neg_norm_adj
        self.embedding_dict = self._init_model()
        self.device = device
        self.pos_sparse_norm_adj = TorchGraphInterface.convert_sparse_mat_to_tensor(self.pos_norm_adj).to(self.device)
        self.neg_sparse_norm_adj = TorchGraphInterface.convert_sparse_mat_to_tensor(self.neg_norm_adj).to(self.device)
        
    def update_neg_adj(self, new_adj):
        if isinstance(new_adj, (sparse.csr_matrix, sparse.csc_matrix, sparse.coo_matrix)):
            self.neg_sparse_norm_adj = TorchGraphInterface.convert_sparse_mat_to_tensor(new_adj).to(self.device)
        else:
            self.neg_sparse_norm_adj = new_adj
            

    def _init_model(self):
        initializer = nn.init.xavier_uniform_
        embedding_dict = nn.ParameterDict({
            'pos_user_emb': nn.Parameter(initializer(torch.empty(self.data.user_num, self.emb_size))),
            'pos_item_emb': nn.Parameter(initializer(torch.empty(self.data.item_num, self.emb_size))),
            'neg_user_emb': nn.Parameter(initializer(torch.empty(self.data.user_num, self.emb_size))),
            'neg_item_emb': nn.Parameter(initializer(torch.empty(self.data.item_num, self.emb_size))),
        })
        return embedding_dict

    def forward(self, perturbed=False):
        pos_ego_embeddings = torch.cat([self.embedding_dict['pos_user_emb'], self.embedding_dict['pos_item_emb']], 0)
        neg_ego_embeddings = torch.cat([self.embedding_dict['neg_user_emb'], self.embedding_dict['neg_item_emb']], 0)
        
        pos_all_embeddings = []
        neg_all_embeddings = []
        pos_all_embeddings_cl = pos_ego_embeddings
        neg_all_embeddings_cl = neg_ego_embeddings
        for k in range(self.n_layers):
            pos_ego_embeddings = torch.sparse.mm(self.pos_sparse_norm_adj, pos_ego_embeddings)
            neg_ego_embeddings = torch.sparse.mm(self.neg_sparse_norm_adj, neg_ego_embeddings)
            if perturbed:
                noise = neg_ego_embeddings.clone().detach()
                norm = torch.norm(noise, p=2, dim=-1, keepdim=True)
                norm = torch.clamp(norm, min=1e-8)
                noise = noise / norm
                pos_ego_embeddings += torch.sign(pos_ego_embeddings) * F.normalize(noise, dim=-1) * self.eps
                
                neg_noise = pos_ego_embeddings.clone().detach()
                neg_norm = torch.norm(neg_noise, p=2, dim=-1, keepdim=True)
                neg_norm = torch.clamp(neg_norm, min=1e-8)
                neg_noise = neg_noise / neg_norm
                neg_ego_embeddings += torch.sign(neg_ego_embeddings) * F.normalize(neg_noise, dim=-1) * self.eps
            
            pos_all_embeddings.append(pos_ego_embeddings)
            neg_all_embeddings.append(neg_ego_embeddings)

            if k==self.layer_cl-1:
                pos_all_embeddings_cl = pos_ego_embeddings
                neg_all_embeddings_cl = neg_ego_embeddings

        pos_final_embeddings = torch.stack(pos_all_embeddings, dim=1)
        pos_final_embeddings = torch.mean(pos_final_embeddings, dim=1)
        pos_user_all_embeddings, pos_item_all_embeddings = torch.split(pos_final_embeddings, [self.data.user_num, self.data.item_num])
        pos_user_all_embeddings_cl, pos_item_all_embeddings_cl = torch.split(pos_all_embeddings_cl, [self.data.user_num, self.data.item_num])
        
                
        neg_final_embeddings = torch.stack(neg_all_embeddings, dim=1)
        neg_final_embeddings = torch.mean(neg_final_embeddings, dim=1)
        neg_user_all_embeddings, neg_item_all_embeddings = torch.split(neg_final_embeddings, [self.data.user_num, self.data.item_num])
        neg_user_all_embeddings_cl, neg_item_all_embeddings_cl = torch.split(neg_all_embeddings_cl, [self.data.user_num, self.data.item_num])
        
        if perturbed:
            return pos_user_all_embeddings, pos_item_all_embeddings,pos_user_all_embeddings_cl, pos_item_all_embeddings_cl,neg_user_all_embeddings, neg_item_all_embeddings,neg_user_all_embeddings_cl, neg_item_all_embeddings_cl
        return pos_user_all_embeddings, pos_item_all_embeddings,neg_user_all_embeddings, neg_item_all_embeddings
        


