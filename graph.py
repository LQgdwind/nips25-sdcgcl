import numpy as np
from collections import defaultdict
import scipy.sparse as sp
import pickle
import numpy as np
import scipy.sparse as sp
from random import shuffle,randint,choice,sample
import torch

class Sign_Data(object):
    def __init__(self, conf, pos_training, neg_training,training, test):
        self.config = conf
        self.pos_training_data = pos_training
        self.neg_training_data = neg_training
        self.training_data = training
        self.test_data = test 

class Sign_Graph(object):
    def __init__(self):
        pass

    @staticmethod
    def normalize_graph_mat(adj_mat):
        shape = adj_mat.get_shape()
        rowsum = np.array(adj_mat.sum(1))
        if shape[0] == shape[1]:
            d_inv = np.power(rowsum, -0.5).flatten()
            d_inv[np.isinf(d_inv)] = 0.
            d_mat_inv = sp.diags(d_inv)
            norm_adj_tmp = d_mat_inv.dot(adj_mat)
            norm_adj_mat = norm_adj_tmp.dot(d_mat_inv)
        else:
            d_inv = np.power(rowsum, -1).flatten()
            d_inv[np.isinf(d_inv)] = 0.
            d_mat_inv = sp.diags(d_inv)
            norm_adj_mat = d_mat_inv.dot(adj_mat)
        return norm_adj_mat

    def convert_to_laplacian_mat(self, adj_mat):
        pass

class Interaction(Sign_Data, Sign_Graph):
    def __init__(self, conf, pos_training, neg_training, training, test):
        Sign_Graph.__init__(self)
        Sign_Data.__init__(self, conf, pos_training, neg_training, training, test)
        
        self.num_samples = 5
        self.sample_rate = 0.1
        self.walk_length = 5
        self.num_walks = 3

        self.user = {}
        self.item = {}
        self.id2user = {}
        self.id2item = {}
        self.common_user_interactions = {}
        self.common_item_interactions = {}
        self.training_set_u = defaultdict(dict)
        self.training_set_i = defaultdict(dict)
        self.test_set = defaultdict(dict)
        self.test_set_item = set()
        self.__generate_set()
        
        self.user_num = len(self.training_set_u)
        self.item_num = len(self.training_set_i)
        self.pos_ui_adj, self.neg_ui_adj = self.__create_sparse_bipartite_adjacency()
        self.pos_norm_adj = self.normalize_graph_mat(self.pos_ui_adj)
        self.neg_norm_adj = self.normalize_graph_mat(self.neg_ui_adj)  
        
        self.pos_interaction_mat = self.__create_pos_sparse_interaction_matrix()
        self.full_neg_interaction_mat = self.__create_neg_sparse_interaction_matrix()
        self.neg_interaction_mat = None
        
        print("Precomputing negative graph samples...")
        self.neg_graph_samples = []
        self.neg_norm_adj_samples = []
        self.__precompute_neg_graph_samples()
        print(f"Generated {len(self.neg_graph_samples)} negative graph samples")
        
        if len(self.neg_norm_adj_samples) > 0:
            self.update_current_neg_graph(0)

    def update_current_neg_graph(self, index):
        """更新当前使用的负图"""
        if 0 <= index < len(self.neg_graph_samples):
            self.neg_norm_adj = self.neg_norm_adj_samples[index]
            self.neg_interaction_mat = self._extract_interaction_mat_from_adj(self.neg_graph_samples[index])
            return True
        return False
    
    def _extract_interaction_mat_from_adj(self, adj_mat):
        """从邻接矩阵提取用户-物品交互矩阵"""
        interaction_mat = adj_mat[:self.user_num, self.user_num:].tocsr()
        return interaction_mat
        
    def __generate_set(self):
        for entry in self.training_data:
            user, item, rating = entry
            if user not in self.user:
                self.user[user] = len(self.user)
                self.id2user[self.user[user]] = user
            if item not in self.item:
                self.item[item] = len(self.item)
                self.id2item[self.item[item]] = item
            self.training_set_u[user][item] = rating
            self.training_set_i[item][user] = rating
        
        self.pos_training_set_u = defaultdict(dict)
        self.pos_training_set_i = defaultdict(dict)
        self.neg_training_set_u = defaultdict(dict) 
        self.neg_training_set_i = defaultdict(dict)

        for user, item, rating in self.pos_training_data:
            self.pos_training_set_u[user][item] = rating
            self.pos_training_set_i[item][user] = rating

        for user, item, rating in self.neg_training_data:
            self.neg_training_set_u[user][item] = rating
            self.neg_training_set_i[item][user] = rating
        
        for entry in self.test_data:
            user, item, rating = entry
            if user not in self.user or item not in self.item:
                continue
            self.test_set[user][item] = rating
            self.test_set_item.add(item)
            
    def __create_pos_sparse_interaction_matrix(self):
        """
        return a sparse adjacency matrix with the shape (user number, item number)
        """
        row, col, entries = [], [], []
        for pair in self.pos_training_data:
            row += [self.user[pair[0]]]
            col += [self.item[pair[1]]]
            entries += [1.0]
        pos_interaction_mat = sp.csr_matrix((entries, (row, col)), shape=(self.user_num,self.item_num),dtype=np.float32)
        return pos_interaction_mat
    
    def __create_neg_sparse_interaction_matrix(self):
        """
        return a sparse adjacency matrix with the shape (user number, item number)
        """
        row, col, entries = [], [], []
        for pair in self.neg_training_data:
            row += [self.user[pair[0]]]
            col += [self.item[pair[1]]]
            entries += [1.0]
        neg_interaction_mat = sp.csr_matrix((entries, (row, col)), shape=(self.user_num,self.item_num),dtype=np.float32)
        return neg_interaction_mat
    
    
    
    def pos_user_rated(self, u):
        return list(self.pos_training_set_u[u].keys()), list(self.pos_training_set_u[u].values())

    def neg_user_rated(self, u):
        return list(self.neg_training_set_u[u].keys()), list(self.neg_training_set_u[u].values())

    def preprocess_common_interactions(self):
        """预处理共同用户和物品的交互信息"""
        common_users = set(self.pos_training_set_u.keys()) & set(self.neg_training_set_u.keys())
        
        for user in common_users:
            pos_items = [self.item[item] for item in self.pos_training_set_u[user].keys()]
            neg_items = [self.item[item] for item in self.neg_training_set_u[user].keys()]
            if pos_items and neg_items:  
                self.common_user_interactions[self.user[user]] = (pos_items, neg_items)

        common_items = set(self.pos_training_set_i.keys()) & set(self.neg_training_set_i.keys())
        
        for item in common_items:
            pos_users = [self.user[user] for user in self.pos_training_set_i[item].keys()]
            neg_users = [self.user[user] for user in self.neg_training_set_i[item].keys()]
            if pos_users and neg_users:  
                self.common_item_interactions[self.item[item]] = (pos_users, neg_users)

    def __create_sparse_bipartite_adjacency(self, self_connection=False):
        '''创建稀疏邻接矩阵并预处理共同交互'''
        pos_n_nodes = self.user_num + self.item_num
        pos_row_idx = [self.user[pair[0]] for pair in self.pos_training_data]
        pos_col_idx = [self.item[pair[1]] for pair in self.pos_training_data]
        pos_user_np = np.array(pos_row_idx)
        pos_item_np = np.array(pos_col_idx)
        pos_ratings = np.ones_like(pos_user_np, dtype=np.float32)
        pos_tmp_adj = sp.csr_matrix((pos_ratings, (pos_user_np, pos_item_np + self.user_num)), 
                                  shape=(pos_n_nodes, pos_n_nodes), dtype=np.float32)
        pos_adj_mat = pos_tmp_adj + pos_tmp_adj.T
        
        neg_n_nodes = self.user_num + self.item_num   
        neg_row_idx = [self.user[pair[0]] for pair in self.neg_training_data]
        neg_col_idx = [self.item[pair[1]] for pair in self.neg_training_data]
        neg_user_np = np.array(neg_row_idx)
        neg_item_np = np.array(neg_col_idx)
        neg_ratings = np.ones_like(neg_user_np, dtype=np.float32)
        neg_tmp_adj = sp.csr_matrix((neg_ratings, (neg_user_np, neg_item_np + self.user_num)), 
                                  shape=(neg_n_nodes, neg_n_nodes), dtype=np.float32)
        neg_adj_mat = neg_tmp_adj + neg_tmp_adj.T

        if self_connection:
            pos_adj_mat += sp.eye(pos_n_nodes)
            neg_adj_mat += sp.eye(neg_n_nodes)
        
        self.preprocess_common_interactions()
        
        return pos_adj_mat, neg_adj_mat

    def get_common_interactions(self, user_id=None, item_id=None):
        """获取预处理的共同交互信息"""
        user_interactions = None
        item_interactions = None
        
        if user_id is not None and user_id in self.common_user_interactions:
            user_interactions = self.common_user_interactions[user_id]
            
        if item_id is not None and item_id in self.common_item_interactions:
            item_interactions = self.common_item_interactions[item_id]
            
        return user_interactions, item_interactions

    def convert_to_laplacian_mat(self, adj_mat):
        adj_shape = adj_mat.get_shape()
        n_nodes = adj_shape[0]+adj_shape[1]
        (user_np_keep, item_np_keep) = adj_mat.nonzero()
        ratings_keep = adj_mat.data
        tmp_adj = sp.csr_matrix((ratings_keep, (user_np_keep, item_np_keep + adj_shape[0])),shape=(n_nodes, n_nodes),dtype=np.float32)
        tmp_adj = tmp_adj + tmp_adj.T
        return self.normalize_graph_mat(tmp_adj)

    def get_user_id(self, u):
        if u in self.user:
            return self.user[u]

    def get_item_id(self, i):
        if i in self.item:
            return self.item[i]

    def training_size(self):
        return len(self.user), len(self.item), len(self.training_data)

    def test_size(self):
        return len(self.test_set), len(self.test_set_item), len(self.test_data)

    def contain(self, u, i):
        'whether user u rated item i'
        if u in self.user and i in self.training_set_u[u]:
            return True
        else:
            return False

    def contain_user(self, u):
        'whether user is in training set'
        if u in self.user:
            return True
        else:
            return False

    def contain_item(self, i):
        """whether item is in training set"""
        if i in self.item:
            return True
        else:
            return False

    def user_rated(self, u):
        return list(self.training_set_u[u].keys()), list(self.training_set_u[u].values())

    def item_rated(self, i):
        return list(self.training_set_i[i].keys()), list(self.training_set_i[i].values())

    def row(self, u):
        u = self.id2user[u]
        k, v = self.user_rated(u)
        vec = np.zeros(len(self.item))
        for pair in zip(k, v):
            iid = self.item[pair[0]]
            vec[iid] = pair[1]
        return vec

    def col(self, i):
        i = self.id2item[i]
        k, v = self.item_rated(i)
        vec = np.zeros(len(self.user))
        for pair in zip(k, v):
            uid = self.user[pair[0]]
            vec[uid] = pair[1]
        return vec

    def matrix(self):
        m = np.zeros((len(self.user), len(self.item)))
        for u in self.user:
            k, v = self.user_rated(u)
            vec = np.zeros(len(self.item))
            for pair in zip(k, v):
                iid = self.item[pair[0]]
                vec[iid] = pair[1]
            m[self.user[u]] = vec
        return m
    

    def __precompute_neg_graph_samples(self):
        """预计算多个负图采样，从高流行度节点开始随机游走"""
        neg_rows, neg_cols = self.neg_ui_adj.nonzero()
        neg_data = self.neg_ui_adj.data
        
        adj_lists = defaultdict(list)
        node_degrees = defaultdict(int)
        
        for row, col in zip(neg_rows, neg_cols):
            adj_lists[row].append(col)
            adj_lists[col].append(row)
            node_degrees[row] += 1
            node_degrees[col] += 1
        
        nodes = list(node_degrees.keys())
        degrees = np.array([node_degrees[n] for n in nodes])
        
        temperature = 0.1  
        exp_degrees = np.exp(degrees / (np.max(degrees) * temperature))
        node_probs = exp_degrees / exp_degrees.sum()
        
        for sample_idx in range(self.num_samples):
            num_start_nodes = int(len(adj_lists) * self.sample_rate)
            start_nodes = np.random.choice(
                nodes,
                size=num_start_nodes,
                replace=False,
                p=node_probs
            )
            
            sampled_nodes = set()
            node_importance = {}  
            
            for start_node in start_nodes:
                node_importance[start_node] = node_degrees[start_node]
                
                for _ in range(self.num_walks):
                    current_node = start_node
                    walk_length = self.walk_length
                    sampled_nodes.add(current_node)
                    
                    while walk_length > 0 and current_node in adj_lists and adj_lists[current_node]:
                        neighbors = adj_lists[current_node]
                        neighbor_degrees = np.array([node_degrees[n] for n in neighbors])
                        neighbor_probs = neighbor_degrees / neighbor_degrees.sum()
                        
                        current_node = np.random.choice(neighbors, p=neighbor_probs)
                        sampled_nodes.add(current_node)
                        
                        if current_node not in node_importance:
                            node_importance[current_node] = 0
                        node_importance[current_node] += node_degrees[current_node] * (walk_length / self.walk_length)
                        
                        walk_length -= 1
            
            keep_indices = []
            for i, (row, col) in enumerate(zip(neg_rows, neg_cols)):
                if row in sampled_nodes and col in sampled_nodes:
                    edge_importance = (
                        node_importance.get(row, 0) + 
                        node_importance.get(col, 0)
                    ) / 2
                    if edge_importance > 0:
                        keep_indices.append(i)
            
            sampled_neg_adj = sp.csr_matrix(
                (neg_data[keep_indices],
                (neg_rows[keep_indices], neg_cols[keep_indices])),
                shape=self.neg_ui_adj.shape
            )
            
            sampled_neg_adj = sampled_neg_adj + sampled_neg_adj.T
            
            norm_sampled_adj = self.normalize_graph_mat(sampled_neg_adj)
            
            self.neg_graph_samples.append(sampled_neg_adj)
            self.neg_norm_adj_samples.append(norm_sampled_adj)
            
            print(f"Generated sample {sample_idx + 1}/{self.num_samples}")

    def get_neg_graph_sample(self, index=None):
        """获取预计算的负图样本并更新当前使用的负图"""
        if index is None:
            index = np.random.randint(len(self.neg_norm_adj_samples))
        
        self.update_current_neg_graph(index)
        
        return self.neg_norm_adj_samples[index]


def sign_next_batch_pairwise(data, batch_size, n_negs=1):
    pos_training_data = data.pos_training_data
    neg_training_data = data.neg_training_data
    
    #shuffle(pos_training_data)
    #shuffle(neg_training_data)
    
    ptr = 0
    pos_data_size = len(pos_training_data)
    neg_data_size = len(neg_training_data)
    
    neg_batch_size = int(batch_size * neg_data_size / pos_data_size)
    neg_ptr = 0
    
    while ptr < pos_data_size:
        if ptr + batch_size < pos_data_size:
            batch_end = ptr + batch_size
        else:
            batch_end = pos_data_size
        pos_users = [pos_training_data[idx][0] for idx in range(ptr, batch_end)]
        pos_items = [pos_training_data[idx][1] for idx in range(ptr, batch_end)]
        ptr = batch_end
        
        if neg_ptr + neg_batch_size < neg_data_size:
            neg_batch_end = neg_ptr + neg_batch_size
        else:
            neg_batch_end = neg_data_size
        neg_users = [neg_training_data[idx][0] for idx in range(neg_ptr, neg_batch_end)]
        neg_items = [neg_training_data[idx][1] for idx in range(neg_ptr, neg_batch_end)]
        neg_ptr = neg_batch_end
        
        u_idx, i_idx, j_idx = [], [], []
        u2_idx, i2_idx, j2_idx = [], [], []
        
        # For storing indices of interactions with the same items/users
        user_pos_items_idx, user_neg_items_idx = [], []  # Items indices for common users
        item_pos_users_idx, item_neg_users_idx = [], []  # Users indices for common items
        
        item_list = list(data.item.keys())
        for i, user in enumerate(pos_users):
            u_idx.append(data.user[user])
            i_idx.append(data.item[pos_items[i]])
            for _ in range(n_negs):
                neg_item = choice(item_list)
                while neg_item in data.training_set_u[user]:
                    neg_item = choice(item_list)
                j_idx.append(data.item[neg_item])
        
        if neg_data_size != 0:
            for i, user in enumerate(neg_users):
                u2_idx.append(data.user[user])
                i2_idx.append(data.item[neg_items[i]])
                for _ in range(n_negs):
                    neg_item = choice(item_list)
                    while neg_item in data.training_set_u[user]:
                        neg_item = choice(item_list)
                    j2_idx.append(data.item[neg_item])
            
            # Find common users and their interactions
            common_users = set(pos_users) & set(neg_users)
            for user in common_users:
                pos_user_items = [data.item[pos_items[i]] for i, u in enumerate(pos_users) if u == user]
                neg_user_items = [data.item[neg_items[i]] for i, u in enumerate(neg_users) if u == user]
                if pos_user_items and neg_user_items:
                    user_pos_items_idx.append(pos_user_items)
                    user_neg_items_idx.append(neg_user_items)
            
            # Find common items and their interactions
            common_items = set(pos_items) & set(neg_items)
            for item in common_items:
                pos_item_users = [data.user[pos_users[i]] for i, it in enumerate(pos_items) if it == item]
                neg_item_users = [data.user[neg_users[i]] for i, it in enumerate(neg_items) if it == item]
                if pos_item_users and neg_item_users:
                    item_pos_users_idx.append(pos_item_users)
                    item_neg_users_idx.append(neg_item_users)

            yield u_idx, i_idx, j_idx, u2_idx, i2_idx, j2_idx, user_pos_items_idx, item_pos_users_idx, user_neg_items_idx, item_neg_users_idx
        else:
            yield u_idx, i_idx, j_idx, [], [], [], [], [], [], []
            
        if neg_ptr >= neg_data_size:
            neg_ptr = 0
            #shuffle(neg_training_data)
            
        
class TorchGraphInterface(object):
    def __init__(self):
        pass

    @staticmethod
    def convert_sparse_mat_to_tensor(X):
        coo = X.tocoo()
        i = torch.LongTensor([coo.row, coo.col])
        v = torch.from_numpy(coo.data).float()
        return torch.sparse.FloatTensor(i, v, coo.shape)