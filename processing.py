import numpy as np
import json
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

# 超参数
min_len = 10 # 序列长度下限

class KTDataset(Dataset):
    def __init__(self, features, questions, answers):
        super(KTDataset, self).__init__()
        self.features = features
        self.questions = questions
        self.answers = answers

    def __getitem__(self, index):
        return self.features[index], self.questions[index], self.answers[index]

    def __len__(self):
        return len(self.features)


def pad_collate(batch):
    (features, questions, answers) = zip(*batch)
    features = [torch.LongTensor(ft) for ft in features]
    questions = [torch.LongTensor(qt) for qt in questions]
    answers = [torch.LongTensor(ans) for ans in answers]
    feature_pad = pad_sequence(features, batch_first=True, padding_value=-1)
    question_pad = pad_sequence(questions, batch_first=True, padding_value=-1)
    answer_pad = pad_sequence(answers, batch_first=True, padding_value=-1)
    return feature_pad, question_pad, answer_pad


def extract_record(record):
    feature = []
    ability = []
    answer = []
    for rec in record:
        ability.append(rec[0])
        answer.append(rec[1])
        feature.append(rec[0]*2+rec[1])
    return feature, ability, answer, len(ability)


def extract_data():
    feature_list = []
    question_list = []
    answer_list = []
    with open(f"data/student_list.json", 'r', encoding='UTF-8') as f:
        student_list = json.load(f)
    for student in student_list:
        with open(f"data/response/{student}_cogability.json", 'r', encoding='UTF-8') as f:
            record = json.load(f)
        feature, knowledge, answer, seq_len = extract_record(record)
        if seq_len >= min_len:
            feature_list.append(feature)
            question_list.append(knowledge)
            answer_list.append(answer)
    return feature_list, question_list, answer_list, len(feature_list)


def load_dataset(batch_size, train_ratio=0.6, val_ratio=0.2, shuffle=False, use_cuda=True):
    feature_list, question_list, answer_list, student_num = extract_data()
    print('student num: ', student_num)
    
    kt_dataset = KTDataset(feature_list, question_list, answer_list)
    train_size = int(train_ratio * student_num)
    val_size = int(val_ratio * student_num)
    test_size = student_num - train_size - val_size
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(kt_dataset, [train_size, val_size, test_size])
    print('train_size: ', train_size, '  val_size: ', val_size, '  test_size: ', test_size)

    train_data_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=pad_collate)
    valid_data_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=pad_collate)
    test_data_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=pad_collate)

    graph = None
    edge = None
    concept_num, graph, edge = build_transition_graph()
    if use_cuda:
        graph = graph.to(torch.device("cuda:0"))
    return concept_num, graph, edge, train_data_loader, valid_data_loader, test_data_loader


def build_transition_graph():
    with open(f"data/cogability_graph_adjacency_matrix.json", 'r', encoding='UTF-8') as f:
        adj = json.load(f)
    with open(f"data/cogability_graph_edge.json", 'r', encoding='UTF-8') as f:
        edge = json.load(f)
    concept_num = len(edge[0][0])
    graph = np.zeros((concept_num, concept_num))
    for t in adj:
        graph[t[0], t[1]] = t[2]
    graph = torch.from_numpy(graph).float()
    return concept_num, graph, edge


if __name__ == '__main__':
    concept_num, graph, edge, train_loader, valid_loader, test_loader = load_dataset(batch_size=32,
                                                                                     train_ratio=0.6,
                                                                                     val_ratio=0.2,
                                                                                     shuffle=False,
                                                                                     use_cuda=True)
    print(concept_num)