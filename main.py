from conf import ModelConf
from loader import FileIO


class Rec(object):
    def __init__(self, config):
        self.social_data = []
        self.feature_data = []
        self.config = config
        self.pos_training_data,self.neg_training_data,self.training_data = FileIO.load_train_set(config['training.set'], config['model.type'])
        self.test_data = FileIO.load_test_set(config['test.set'], 'graph')
        self.kwargs = {}
        print('Reading data and preprocessing...')

    def execute(self):
        # import the model module
        import_str = 'from ' + self.config['model.name'] + ' import ' + self.config['model.name']
        exec(import_str)
        recommender = self.config['model.name'] + '(self.config,self.pos_training_data,self.neg_training_data,self.training_data,self.test_data,**self.kwargs)'
        eval(recommender).execute()


def run_model(conf_path):
    conf = ModelConf(conf_path)
    rec = Rec(conf)
    return rec.execute()

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-c', type=str, default='./DualFuse.conf', 
                      help='Config file path')
    args = parser.parse_args()
    result = run_model(args.config)
    print(f"Result:", result)

