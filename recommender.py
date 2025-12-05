import numpy as np
from time import time, strftime, localtime
import sys
from os.path import abspath
from graph import Interaction
import math
from sklearn.metrics import roc_auc_score
import numpy as np
import os
from graph import Sign_Data
from conf import OptionConf
from logger import Log
from os.path import abspath
from time import strftime, localtime, time
from numba import jit

class FileIO(object):
    @staticmethod
    def write_file(dir_path, file_name, content):
        """Write content to file"""
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
        with open(os.path.join(dir_path, file_name), 'w', encoding='utf-8') as f:
            if isinstance(content, list):
                for line in content:
                    f.write(str(line))
            else:
                f.write(str(content))

class Sign_Recommender(object):
    def __init__(self, conf, pos_training_set, neg_training_set, training_set, test_set, **kwargs):
        self.config = conf
        self.data = Sign_Data(self.config, pos_training_set, neg_training_set, training_set, test_set)
        self.model_name = self.config['model.name']
        self.ranking = OptionConf(self.config['item.ranking'])
        self.emb_size = int(self.config['embedding.size'])
        self.maxEpoch = int(self.config['num.max.epoch'])
        self.batch_size = int(self.config['batch_size'])
        self.lRate = float(self.config['learnRate'])
        self.reg = float(self.config['reg.lambda'])
        self.output = OptionConf(self.config['output.setup'])
        current_time = strftime("%Y-%m-%d %H-%M-%S", localtime(time()))
        self.model_log = Log(self.model_name, self.model_name + ' ' + current_time)
        self.result = []
        self.recOutput = []

    def initializing_log(self):
        self.model_log.add('### model configuration ###')
        for k in self.config.config:
            self.model_log.add(k + '=' + self.config[k])

    def print_model_info(self):
        print('Model:', self.config['model.name'])
        print('Training Set:', abspath(self.config['training.set']))
        print('Test Set:', abspath(self.config['test.set']))
        print('Embedding Dimension:', self.emb_size)
        print('Maximum Epoch:', self.maxEpoch)
        print('Learning Rate:', self.lRate)
        print('Batch Size:', self.batch_size)
        print('Regularization Parameter:',  self.reg)
        parStr = ''
        if self.config.contain(self.config['model.name']):
            args = OptionConf(self.config[self.config['model.name']])
            for key in args.keys():
                parStr += key[1:] + ':' + args[key] + '  '
            print('Specific parameters:', parStr)

    def build(self):
        pass

    def train(self):
        pass

    def predict(self, u):
        pass

    def test(self):
        pass

    def save(self):
        pass

    def load(self):
        pass

    def evaluate(self, rec_list, raw_scores):
        pass
    
    def execute(self):
        self.initializing_log()
        self.print_model_info()
        print('Initializing and building model...')
        self.build()
        print('Training Model...')
        self.train()
        print('Testing...')
        rec_list, raw_scores = self.test()  
        print('Evaluating...')
        self.evaluate(rec_list, raw_scores)  

class SignGraphRecommender(Sign_Recommender):
    def __init__(self, conf, pos_training_set, neg_training_set, training_set, test_set, **kwargs):
        super(SignGraphRecommender, self).__init__(conf, pos_training_set, neg_training_set, training_set, test_set, **kwargs)
        self.data = Interaction(conf, pos_training_set, neg_training_set, training_set, test_set)
        self.bestPerformance = []
        top = self.ranking['-topN'].split(',')
        self.topN = [int(num) for num in top]
        self.max_N = max(self.topN)

    def test(self,Fast = False):
        def process_bar(num, total):
            rate = float(num) / total
            ratenum = int(50 * rate)
            r = '\rProgress: [{}{}]{}%'.format('+' * ratenum, ' ' * (50 - ratenum), ratenum*2)
            sys.stdout.write(r)
            sys.stdout.flush()

        print("Starting prediction phase...")
        start_time = time()
        rec_list = {}
        raw_scores = {}
        
        
        all_test_users = list(self.data.test_set)
        
        if(Fast):
            np.random.seed(42)
            sampled_users = np.random.choice(all_test_users, size=1000, replace=False)
            user_count = len(sampled_users)
        
        else:
            np.random.seed(42)
            sampled_users = np.random.choice(all_test_users, size=max(1, int(0.1*len(all_test_users))), replace=False)
            user_count = len(sampled_users)
        
        print(f"Testing on {user_count} randomly sampled users (10% of {len(all_test_users)})")

        for i, user in enumerate(sampled_users):
            try:
                candidates = self.predict(user)
                
                if isinstance(candidates, np.ndarray):
                    candidates = candidates.astype(np.float32)  # Ensure float type
                    scores_dict = {self.data.id2item[i]: float(score) 
                                for i, score in enumerate(candidates)}
                    rated_list, _ = self.data.user_rated(user)
                    for item in rated_list:
                        item_idx = self.data.item[item]
                        if item_idx < len(candidates):
                            candidates[item_idx] = float('-inf')
                    
                    top_indices = np.argpartition(candidates, -self.max_N)[-self.max_N:]
                    top_indices = top_indices[np.argsort(-candidates[top_indices])]
                    rec_items = [(self.data.id2item[idx], float(candidates[idx])) 
                            for idx in top_indices]
                    
                else:
                    scores_dict = {self.data.id2item[iid]: score 
                                for iid, score in candidates.items()}
                    
                    rated_list, _ = self.data.user_rated(user)
                    for item in rated_list:
                        if self.data.item[item] in candidates:
                            candidates[self.data.item[item]] = float('-inf')
                            
                    ids, scores = find_k_largest(self.max_N, candidates)
                    rec_items = [(self.data.id2item[idx], score) for idx, score in zip(ids, scores)]
                
                raw_scores[user] = scores_dict
                rec_list[user] = rec_items

            except Exception as e:
                print(f"\nError processing user {user}: {str(e)}")
                rec_list[user] = []
                raw_scores[user] = {}

            if i % 100 == 0:
                process_bar(i, user_count)

        process_bar(user_count, user_count)
        print(f"\nPrediction completed in {time() - start_time:.2f} seconds")
        
        return rec_list, raw_scores

    def evaluate(self, rec_list, raw_scores):
        """Evaluate the model performance"""
        print("\nStarting evaluation phase...")
        start_time = time()
        
        valid_users = {user for user in rec_list if len(rec_list[user]) > 0}
        print(f"\nEvaluating on {len(valid_users)} users with predictions")
        
        self.recOutput = ['userId: recommendations in (itemId, ranking score) pairs, * means the item is hit.\n']
        for user in valid_users:
            line = user + ':'
            for item in rec_list[user]:
                line += f' ({item[0]},{item[1]:.4f})'
                if item[0] in self.data.test_set[user]:
                    line += '*'
            line += '\n'
            self.recOutput.append(line)
        
        current_time = strftime("%Y-%m-%d %H-%M-%S", localtime(time()))
        out_dir = self.output['-dir']
        
        file_name = f"{self.config['model.name']}@{current_time}-top-{self.max_N}items.txt"
        FileIO.write_file(out_dir, file_name, self.recOutput)
        
        test_subset = {user: self.data.test_set[user] for user in valid_users}
        
        self.result = ranking_evaluation(test_subset, rec_list, self.topN, raw_scores)
        file_name = f"{self.config['model.name']}@{current_time}-performance.txt"
        
        self.model_log.add('###Evaluation Results###')
        self.model_log.add('Note: Evaluation performed on sampled users only')
        self.model_log.add(self.result)
        FileIO.write_file(out_dir, file_name, self.result)
        
        print(f'Evaluation completed in {time() - start_time:.2f} seconds')
        print(f'Results saved to {abspath(out_dir)}')
        print(f'The result of {self.model_name}:\n{"".join(self.result)}')

    
    def fast_evaluation(self, epoch):
        """Fast evaluation during training"""
        print('Evaluating the model...')
        rec_list, raw_scores = self.test(True)
        
        valid_users = {user for user in rec_list if len(rec_list[user]) > 0}
        test_subset = {user: self.data.test_set[user] for user in valid_users}
        
        measure = ranking_evaluation(test_subset, rec_list, [self.max_N], raw_scores)
        if len(self.bestPerformance) > 0:
            count = 0
            performance = {}
            for m in measure[1:]:
                k, v = m.strip().split(':')
                performance[k] = float(v)
            for k in self.bestPerformance[1]:
                if self.bestPerformance[1][k] > performance[k]:
                    count += 1
                else:
                    count -= 1
            if count < 0:
                self.bestPerformance[1] = performance
                self.bestPerformance[0] = epoch + 1
                self.save()
        else:
            self.bestPerformance.append(epoch + 1)
            performance = {}
            for m in measure[1:]:
                k, v = m.strip().split(':')
                performance[k] = float(v)
            self.bestPerformance.append(performance)
            self.save()
            
        print('-' * 120)
        print('Real-Time Ranking Performance ' + ' (Top-' + str(self.max_N) + ' Item Recommendation)')
        print(f'Evaluation performed on {len(valid_users)} sampled users')
        measure = [m.strip() for m in measure[1:]]
        print('*Current Performance*')
        print('Epoch:', str(epoch + 1) + ',', '  |  '.join(measure))
        
        bp = ''
        bp += 'Recall' + ':' + str(self.bestPerformance[1]['Recall']) + '  |  '
        bp += 'NDCG' + ':' + str(self.bestPerformance[1]['NDCG']) + '  |  '
        print('*Best Performance* ')
        print('Epoch:', str(self.bestPerformance[0]) + ',', bp)
        print('-' * 120)
        return measure

class Metric(object):
    def __init__(self):
        pass

    @staticmethod
    def hits(origin, res):
        hit_count = {}
        for user in origin:
            items = list(origin[user].keys())
            predicted = [item[0] for item in res[user]]
            hit_count[user] = len(set(items).intersection(set(predicted)))
        return hit_count

    @staticmethod
    def hit_ratio(origin, hits):
        """
        Note: This type of hit ratio calculates the fraction:
         (# retrieved interactions in the test set / #all the interactions in the test set)
        """
        total_num = 0
        for user in origin:
            items = list(origin[user].keys())
            total_num += len(items)
        hit_num = 0
        for user in hits:
            hit_num += hits[user]
        return round(hit_num/total_num,5)

    @staticmethod
    def recall(hits, origin):
        recall_list = [hits[user]/len(origin[user]) for user in hits]
        recall = round(sum(recall_list) / len(recall_list),5)
        return recall


    @staticmethod
    def NDCG(origin,res,N):
        sum_NDCG = 0
        for user in res:
            DCG = 0
            IDCG = 0
            for n, item in enumerate(res[user]):
                if item[0] in origin[user]:
                    DCG+= 1.0/math.log(n+2,2)
            for n, item in enumerate(list(origin[user].keys())[:N]):
                IDCG+=1.0/math.log(n+2,2)
            sum_NDCG += DCG / IDCG
        return round(sum_NDCG / len(res),5)


def ranking_evaluation(origin, res, N, raw_scores=None):
    """Evaluate recommendation results with multiple negative sampling ratios"""
    measure = []
    for n in N:
        predicted = {}
        for user in res:
            predicted[user] = res[user][:n]
        indicators = []
        
        if len(origin) != len(predicted):
            print('The Lengths of test set and predicted set do not match!')
            exit(-1)
            
        print("\nCalculating basic metrics...")
        hits = Metric.hits(origin, predicted)
        
        recall = Metric.recall(hits, origin)
        indicators.append('Recall:' + str(recall) + '\n')
        
        NDCG = Metric.NDCG(origin, predicted, n)
        indicators.append('NDCG:' + str(NDCG) + '\n')
        
            
        measure.append('Top ' + str(n) + '\n')
        measure += indicators
    return measure


@jit(nopython=True)
def find_k_largest(K, candidates):
    n_candidates = []
    for iid, score in enumerate(candidates[:K]):
        n_candidates.append((score, iid))
    heapq.heapify(n_candidates)
    for iid, score in enumerate(candidates[K:]):
        if score > n_candidates[0][0]:
            heapq.heapreplace(n_candidates, (score, iid + K))
    n_candidates.sort(key=lambda d: d[0], reverse=True)
    ids = [item[1] for item in n_candidates]
    k_largest_scores = [item[0] for item in n_candidates]
    return ids, k_largest_scores
