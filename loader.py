import os.path
from os import remove
from re import split

class FileIO(object):
    def __init__(self):
        pass

    @staticmethod
    def write_file(dir, file, content, op='w'):
        if not os.path.exists(dir):
            os.makedirs(dir)
        with open(dir + file, op) as f:
            f.writelines(content)

    @staticmethod
    def delete_file(file_path):
        if os.path.exists(file_path):
            remove(file_path)

    @staticmethod
    def load_train_set(file, rec_type):
        data = []
        pos_data = []
        neg_data = []
        with open(file) as f:
            for line in f:
                items = split('\t', line.strip())
                user_id = items[0]
                item_id = items[1]
                weight = items[2]
                data.append([user_id, item_id, float(weight)])
                if float(weight) > 0:
                    pos_data.append([user_id, item_id, float(weight)])
                else:
                    neg_data.append([user_id, item_id, float(weight)])
        print(f'pos_data: {len(pos_data)}')
        print(f'neg_data: {len(neg_data)}')
        print(f'data: {len(data)}')
        return pos_data, neg_data, data

    @staticmethod
    def load_test_set(file, rec_type):
        data = []
        with open(file) as f:
            for line in f:
                items = split('\t', line.strip())
                user_id = items[0]
                item_id = items[1]
                weight = items[2]
                if float(weight) > 0:
                    data.append([user_id, item_id, float(weight)])

        return data

    
    @staticmethod
    def load_user_list(file):
        user_list = []
        print('loading user List...')
        with open(file) as f:
            for line in f:
                user_list.append(line.strip().split()[0])
        return user_list
