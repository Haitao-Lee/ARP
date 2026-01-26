from torch.utils.data import DataLoader, Dataset, Subset
import numpy as np
import os
from config import args     
import SimpleITK as sitk   
from tqdm import tqdm
import data_preprocess


class dataset(Dataset):
    def __init__(self, img_list, label_list):
        self.img_list = img_list
        self.label_list = label_list
        self.xs = []
        self.ys = []

        class_samples = {0: [], 1: [], 2: []}

        for path in self.img_list:
            try:
                class_index = int(os.path.basename(path).split('_')[1][0])
                post_path = path.replace('PRE', 'POST')

                if not os.path.isfile(post_path):
                    raise FileNotFoundError(f"POST file not found for {path}")

                label2 = np.zeros(3)
                label2[class_index] = 1

                class_samples[class_index].append((path, post_path, label2))
            except (ValueError, IndexError):
                continue

        max_count = max(len(v) for v in class_samples.values() if v)

        for class_index in range(3):
            samples = class_samples[class_index]
            if not samples:
                continue

            num_to_add = max_count - len(samples)
            balanced_samples = samples[:]

            if num_to_add > 0:
                duplicates = samples * (num_to_add // len(samples)) + samples[:num_to_add % len(samples)]
                balanced_samples.extend(duplicates)

            for p, pp, l2 in balanced_samples:
                self.xs.append(p)
                self.ys.append((pp, l2))

    def __getitem__(self, index):
        path = self.xs[index]
        post_path, _y2 = self.ys[index]

        _x = sitk.GetArrayFromImage(sitk.ReadImage(path)).astype(np.float32)
        _y1 = sitk.GetArrayFromImage(sitk.ReadImage(post_path)).astype(np.float32)

        _x[_x < 0.5] = -1
        _x[_x >= 0.5] = 1
        _y1[_y1 < 0.5] = 0
        _y1[_y1 >= 0.5] = 1

        return _x, _y1, _y2
        
    def regullar_dataset(self):
        """
        Balance the dataset by duplicating samples of underrepresented classes.
        """
        # Count the number of samples for each class
        class_counts = [0, 0, 0]
        for _, label2 in self.ys:
            class_index = np.argmax(label2)  # Get the class index (0, 1, or 2)
            class_counts[class_index] += 1

        # Find the maximum count among the classes
        max_count = max(class_counts)

        # Create a new dataset with balanced classes
        balanced_xs = []
        balanced_ys = []

        for class_index in range(3):
            # Get all samples of the current class
            class_samples = [(x, y1, y2) for x, (y1, y2) in zip(self.xs, self.ys) if np.argmax(y2) == class_index]

            # Calculate how many samples need to be added to balance the class
            num_to_add = max_count - len(class_samples)

            # Duplicate samples to balance the class
            balanced_xs.extend([x for x, _, _ in class_samples])
            balanced_ys.extend([(y1, y2) for _, y1, y2 in class_samples])
            if len(class_samples) != 0:
                if num_to_add > 0:
                    duplicates = class_samples * (num_to_add // len(class_samples)) + class_samples[:num_to_add % len(class_samples)]
                    balanced_xs.extend([x for x, _, _ in duplicates])
                    balanced_ys.extend([(y1, y2) for _, y1, y2 in duplicates])

        # Update the dataset with the balanced data
        self.xs = balanced_xs
        self.ys = balanced_ys
        print(f"\nDataset balanced: class counts = {[max_count, max_count, max_count]}")
        
    
    # def __getitem__(self, idx):
    #     path = self.file_list[idx]
    #     _x = np.load(os.path.join(self.img_dir, path))["arr_0"]
    #     _y = np.load(os.path.join(self.label_dir, path))["arr_0"]
    #     _x[_x < 0.5] = -1
    #     _x[_x >= 0.5] = 1
    #     _y[_y < 0.5] = 0
    #     _y[_y >= 0.5] = 1
    #     return _x, _y
    
    def __len__(self): 
        return len(self.xs)
    
    @staticmethod
    def normalize_01(x):
        _m = x.min()
        return (x - _m) / (x.max() - _m + 1e-4)
    
    @staticmethod
    def normalize_255(x):
        return x/255    



# train_x_paths = []
# train_y_paths = []

# train_file_path_list = os.listdir(args.train_img_dir)
# for _, path in tqdm(enumerate(train_file_path_list, 0), total=len(train_file_path_list) - 1, desc="\033[31mCollecting Training Data:\033[0m"):
#     train_x_paths
#     train_x_paths.append(sitk.GetArrayFromImage(sitk.ReadImage(args.train_img_dir + '/' + path)))
#     train_y_paths.append(sitk.GetArrayFromImage(sitk.ReadImage(args.train_label_dir + '/' + path)))
# valid_x_paths = []
# valid_y_paths = []
# valid_file_path_list = os.listdir(args.val_img_dir)
# for _, path in tqdm(enumerate(train_file_path_list, 0), total=len(train_file_path_list) - 1, desc="\033[31mCollecting Validation Data:\033[0m"):
#     valid_x_paths.append(sitk.GetArrayFromImage(sitk.ReadImage(args.val_img_dir + '/' + path)))
#     valid_y_paths.append(sitk.GetArrayFromImage(sitk.ReadImage(args.val_label_dir + '/' + path)))


with open('all_dir_list.txt', 'r', encoding='utf-8') as f:
    lines = [line.strip() for line in f]
    
training_list   = [line for i, line in enumerate(lines) if i % 5 != 4] #[line for i, line in enumerate(lines)]
validation_list = lines[4::5]
train_img_paths = []
train_label_paths = []
valid_img_paths = []
valid_label_paths = []
for line in training_list:
    file_names = data_preprocess.get_file_names(line, 'nii.gz')
    for file_name in file_names:
        if 'PRE' in file_name:
            pre_name = file_name
            post_name = file_name.replace('PRE', 'POST')
    train_img_paths.append(pre_name)
    train_label_paths.append(post_name)

for line in validation_list:
    file_names = data_preprocess.get_file_names(line, 'nii.gz')
    for file_name in file_names:
        if 'PRE' in file_name:
            pre_name = file_name
            post_name = file_name.replace('PRE', 'POST')
    valid_img_paths.append(pre_name)
    valid_label_paths.append(post_name)


train_dataset = dataset(train_img_paths, train_label_paths)
train_loader = DataLoader(dataset=train_dataset, batch_size=1, shuffle=True)
valid_dataset = dataset(valid_img_paths, valid_label_paths)
valid_loader = DataLoader(dataset=valid_dataset, batch_size=1, shuffle=True)

# with open('all_dir_list.txt', 'r', encoding='utf-8') as f:
#     lines = [line.strip() for line in f]

# img_paths = []
# label_paths = []

# for line in lines:
#     file_names = data_preprocess.get_file_names(line, 'nii.gz')
#     for file_name in file_names:
#         if 'PRE' in file_name:
#             pre_name = file_name
#             post_name = file_name.replace('PRE', 'POST')
#     img_paths.append(pre_name)
#     label_paths.append(post_name)



# all_dataset = dataset(img_paths, label_paths)
# all_dataloader = DataLoader(dataset=all_dataset, batch_size=1, shuffle=True)

# total_len = len(all_dataset)  # 374
# train_len, val_len, test_len = 224, 75, 75

# # 生成索引，并按间隔选择（这里使用顺序 + 间隔采样的方式）
# indices = np.arange(total_len)
# # 打乱顺序
# np.random.seed(42)
# np.random.shuffle(indices)

# train_indices = indices[:train_len]
# val_indices   = indices[train_len:train_len+val_len]
# test_indices  = indices[train_len+val_len:train_len+val_len+test_len]

# # 创建子集 dataloader
# train_loader = DataLoader(Subset(all_dataset, train_indices), batch_size=1, shuffle=False)
# val_loader   = DataLoader(Subset(all_dataset, val_indices), batch_size=1, shuffle=False)
# test_loader  = DataLoader(Subset(all_dataset, test_indices), batch_size=1, shuffle=False)

# # 统计 _y2 的分布
# def get_y2_distribution(dataloader):
#     counts = np.zeros(3, dtype=int)  # 假设 3 类
#     for _, _, y2 in dataloader:
#         # 如果 y2 是 one-hot
#         if y2.ndim > 1:
#             y2 = np.argmax(y2, axis=1)
#         for label in y2:
#             counts[int(label)] += 1
#     return counts

# print("Train _y2 distribution:", get_y2_distribution(train_loader))
# print("Val   _y2 distribution:", get_y2_distribution(val_loader))
# print("Test  _y2 distribution:", get_y2_distribution(test_loader))